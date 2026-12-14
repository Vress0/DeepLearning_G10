"""
stylo_kit.metrics — 與 Checkpoint 2 相同的評估方式：Balanced Accuracy、Macro F1、提供者層級 BA、
prompt 層級成對 cluster bootstrap；以及收集 D 組自訂訓練迴圈結果的 `ResultCollector`。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

PROVIDER = {
    "claude-fable-5": "Anthropic", "claude-opus-4-6": "Anthropic", "claude-opus-4-8": "Anthropic",
    "claude-opus-5": "Anthropic", "claude-sonnet-5": "Anthropic",
    "gemini-3.1-pro-preview": "Google", "gemini-3.6-flash": "Google", "gemini-3.7-flash": "Google",
    "gemini-3.8-flash": "Google",
    "gpt-5.5": "OpenAI", "gpt-5.6-luna": "OpenAI", "gpt-5.6-sol": "OpenAI", "gpt-5.6-terra": "OpenAI",
    "gpt-6-astra": "OpenAI",
    "glm-5.3": "ZAI", "glm-5.3-flash": "ZAI", "kimi-k3": "Moonshot AI", "qwen3.8-max": "Qwen",
}
MODEL_ORDER = list(PROVIDER)                     # 固定的 18 類順序（label id = MODEL_ORDER.index(name)）
LABEL2ID = {m: i for i, m in enumerate(MODEL_ORDER)}


def encode_labels(models) -> np.ndarray:
    """模型名稱 → 0..17（固定對照表，不需要 fit，避免各組員的類別順序不一致）。"""
    return np.array([LABEL2ID[m] for m in models], dtype=np.int64)


def decode_labels(ids) -> np.ndarray:
    return np.array([MODEL_ORDER[i] for i in ids], dtype=object)


def fold_metrics(y_true, y_pred) -> dict:
    """y_true／y_pred 為模型名稱字串。"""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "accuracy": accuracy_score(y_true, y_pred),
        "provider_balanced_accuracy": balanced_accuracy_score(pd.Series(y_true).map(PROVIDER),
                                                              pd.Series(y_pred).map(PROVIDER)),
    }


def prompt_bootstrap_diff(y, pred_a, pred_b, groups, n_boot: int = 2000, seed: int = 42) -> np.ndarray:
    """以 prompt 為單位重抽：BA(b) − BA(a) 的 bootstrap 分布（與 CP2 相同）。"""
    y, pred_a, pred_b, groups = map(np.asarray, (y, pred_a, pred_b, groups))
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx_by_g = {g: np.where(groups == g)[0] for g in ug}
    out = np.empty(n_boot)
    for i in range(n_boot):
        ix = np.concatenate([idx_by_g[g] for g in rng.choice(ug, size=len(ug), replace=True)])
        out[i] = balanced_accuracy_score(y[ix], pred_b[ix]) - balanced_accuracy_score(y[ix], pred_a[ix])
    return out


def compare_conditions(fold_df: pd.DataFrame, oof: dict, y, groups, a: str, b: str, n_boot: int = 2000) -> dict:
    """條件 a → b 的配對比較：各折差異、改善折數、OOF 差異、prompt bootstrap 95% CI。"""
    fa = fold_df[fold_df.condition == a].set_index("fold").balanced_accuracy.sort_index()
    fb = fold_df[fold_df.condition == b].set_index("fold").balanced_accuracy.sort_index()
    if not fa.index.equals(fb.index):
        raise ValueError("兩個條件的 fold 不一致，不能配對比較")
    d = fb - fa
    mask = pd.notna(oof[a]) & pd.notna(oof[b])
    yy, ga, gb, gg = np.asarray(y)[mask], np.asarray(oof[a])[mask], np.asarray(oof[b])[mask], np.asarray(groups)[mask]
    boot = prompt_bootstrap_diff(yy, ga, gb, gg, n_boot=n_boot)
    return {"from": a, "to": b, "ba_from_mean": fa.mean(), "ba_to_mean": fb.mean(),
            "fold_diff_mean_pp": d.mean() * 100, "fold_diff_std_pp": d.std(ddof=1) * 100 if len(d) > 1 else np.nan,
            "folds_improved": int((d > 0).sum()), "n_folds": len(d),
            "fold_diffs_pp": ";".join(f"{v * 100:+.2f}" for v in d),
            "oof_diff_pp": (balanced_accuracy_score(yy, gb) - balanced_accuracy_score(yy, ga)) * 100,
            "ci95_low_pp": np.quantile(boot, 0.025) * 100, "ci95_high_pp": np.quantile(boot, 0.975) * 100,
            "p_boot_le0": float((boot <= 0).mean()), "n_oof_docs": int(mask.sum())}


class ResultCollector:
    """收集任何訓練流程（包含 D 組自己的 fine-tuning 迴圈）在外層驗證集上的預測，產生與 CP2 相同格式的結果表。

    >>> rc = ResultCollector(y=df.model, groups=df.prompt_id)
    >>> rc.add("T0_transformer", fold=k, val_idx=split.val_idx, y_pred=pred_names, seed=0)
    >>> rc.fold_table(); rc.compare("T0_transformer", "T1_transformer_stylo")
    """

    def __init__(self, y, groups):
        self.y, self.groups = np.asarray(y), np.asarray(groups)
        self.rows, self.preds = [], {}

    def add(self, condition: str, fold: int, val_idx, y_pred, seed="ensemble", **extra) -> dict:
        val_idx, y_pred = np.asarray(val_idx), np.asarray(y_pred, dtype=object)
        if len(val_idx) != len(y_pred):
            raise ValueError("val_idx 與 y_pred 長度不同")
        unknown = set(y_pred) - set(MODEL_ORDER)
        if unknown:
            raise ValueError(f"預測中有不在 18 類清單的標籤：{sorted(unknown)[:3]}")
        row = {"condition": condition, "fold": int(fold), "seed": seed, "n_val": len(val_idx),
               **fold_metrics(self.y[val_idx], y_pred), **extra}
        self.rows.append(row)
        key = (condition, seed)
        if key not in self.preds:
            self.preds[key] = np.full(len(self.y), None, dtype=object)
        if pd.notna(self.preds[key][val_idx]).any():
            raise ValueError(f"{key} 的部分文章已經有預測（重複加入同一 fold？）")
        self.preds[key][val_idx] = y_pred
        return row

    def fold_table(self, seed="ensemble") -> pd.DataFrame:
        df = pd.DataFrame(self.rows)
        return df[df.seed.astype(str) == str(seed)].reset_index(drop=True)

    def oof(self, condition: str, seed="ensemble") -> np.ndarray:
        return self.preds[(condition, seed)]

    def summary(self, seed="ensemble") -> pd.DataFrame:
        ft = self.fold_table(seed)
        g = ft.groupby("condition")
        out = g[["balanced_accuracy", "macro_f1", "provider_balanced_accuracy"]].agg(["mean", "std"])
        out.columns = [f"{a}_{b}" for a, b in out.columns]
        out["n_folds"] = g.size()
        return out.reset_index()

    def compare(self, a: str, b: str, seed="ensemble", n_boot: int = 2000) -> dict:
        ft = self.fold_table(seed)
        return compare_conditions(ft, {a: self.oof(a, seed), b: self.oof(b, seed)}, self.y, self.groups, a, b, n_boot)
