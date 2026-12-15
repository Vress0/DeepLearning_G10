"""
cp3_common.py — Checkpoint 3 統一 fold 重跑的共用工具（只讀既有資料夾，不修改）

- 外層 fold 來源：Part A CP3 的 shared_prompt_folds.csv（= Part D 的 StratifiedGroupKFold，fold 0–4）。
  檔案由 `git show origin/part_a_checkpoint3:part_a/checkpoint3/results/shared_prompt_folds.csv` 取得，
  存在 fold_source/，並以 SHA-256 固定；本程式不呼叫任何 splitter 產生外層 fold。
- 依 prompt_id 對應到每篇文章，並檢查：涵蓋全部 2,699 篇、每個 prompt 只在一折、每折 18 類、
  與 Part D 實際 validation_predictions.csv 的 fold 逐篇相同。
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True                       # 不在既有資料夾產生 __pycache__
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import numpy as np
import pandas as pd

CP3 = Path(__file__).resolve().parent                # part_c/01_stylometry_and_fusion/CP3/C_checkpoint3_unified_folds
CORE = CP3.parent.parent
PART_C = CORE.parent
REPO = PART_C.parent
CP2_DIR = CORE / "CP2" / "C_checkpoint2_feature_engineering"
KIT_DIR = CORE / "CP2" / "C_integration_kit"
TF_DIR = CORE / "CP2" / "C_transformer_fusion"
ST_DIR = CORE / "CP2" / "C_stacking_ensemble"
DATA = PART_C / "name-that-llm" / "train.csv"

FOLD_FILE = CP3 / "fold_source" / "shared_prompt_folds.csv"
FOLD_FILE_SHA256 = "8c6ae79c30ca76a12bd1ecebab1a521299d9469c8e35d517d673a87aefab62aa"
FOLD_GIT_SOURCE = "origin/part_a_checkpoint3:part_a/checkpoint3/results/shared_prompt_folds.csv"
TRAIN_MD5 = "61f581c1bdd4664d588a7c23c413ba0a"
RULE_FILE = CP3 / "SUBMISSION_RULE.md"

# 開發用快速檢查時以 CP3_SMOKE_DIR 把輸出導到別處（正式結果不設定）
_SMOKE_DIR = os.environ.get("CP3_SMOKE_DIR")
RESULTS = Path(_SMOKE_DIR) / "results" if _SMOKE_DIR else CP3 / "results"
CACHE = Path(_SMOKE_DIR) / "cache" if _SMOKE_DIR else CP3 / "cache"   # 逐篇資料（含 id、標籤、預測）；已列入 .gitignore
FIGURES = RESULTS.parent / "figures"
TEST = RESULTS.parent / "test"   # 沒有人會讀、刪掉也不影響的細節檔

N_BOOT = 2000


def add_paths(*dirs: Path) -> None:
    """把既有模組資料夾加入 import 路徑（含 joblib 子行程）。"""
    for d in dirs:
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))
    os.environ["PYTHONPATH"] = os.pathsep.join([str(d) for d in dirs] + [os.environ.get("PYTHONPATH", "")])


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def md5_file(path: Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def require_rule() -> str:
    """提交規則必須在跑分前就存在；回傳其 SHA-256 以寫入 run_config。"""
    if not RULE_FILE.exists():
        raise SystemExit(f"找不到事前寫定的提交規則 {RULE_FILE}，拒絕執行")
    return sha256_file(RULE_FILE)


def load_train() -> pd.DataFrame:
    md5 = md5_file(DATA)
    assert md5 == TRAIN_MD5, f"train.csv MD5 不符：{md5}"
    df = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    assert list(df.columns) == ["id", "prompt_id", "text", "model"]
    assert len(df) == 2699 and df.id.is_unique and df.prompt_id.nunique() == 150 and df.model.nunique() == 18
    return df


def _git_show_fold_file() -> bytes | None:
    try:
        return subprocess.run(["git", "-C", str(REPO), "show", FOLD_GIT_SOURCE], capture_output=True, check=True).stdout
    except Exception:
        return None


def load_unified_folds(df: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """回傳每篇文章的外層 fold（0–4，依 df 列順序）與檢查紀錄。"""
    assert sha256_file(FOLD_FILE) == FOLD_FILE_SHA256, "fold_source/shared_prompt_folds.csv 被改過"
    git_bytes = _git_show_fold_file()
    git_identical = None if git_bytes is None else (hashlib.sha256(git_bytes).hexdigest() == FOLD_FILE_SHA256)
    if git_identical is False:
        raise AssertionError("本機 fold 檔與 origin/part_a_checkpoint3 上的版本不同")

    table = pd.read_csv(FOLD_FILE, dtype={"prompt_id": str, "fold": int})
    assert list(table.columns) == ["prompt_id", "fold"] and table.prompt_id.is_unique and len(table) == 150
    assert set(table.fold) == {0, 1, 2, 3, 4}
    fmap = table.set_index("prompt_id").fold
    missing = set(df.prompt_id) - set(fmap.index)
    assert not missing, f"有 {len(missing)} 個 prompt 不在 fold 表"
    fold = df.prompt_id.map(fmap).to_numpy(dtype=int)

    groups, y = df.prompt_id.to_numpy(), df.model.to_numpy()
    rows = []
    for k in range(5):
        tr, va = fold != k, fold == k
        overlap = set(groups[tr]) & set(groups[va])
        assert not overlap
        assert pd.Series(y[va]).nunique() == 18 and pd.Series(y[tr]).nunique() == 18
        vc = pd.Series(y[va]).value_counts()
        rows.append({"fold": k, "n_val": int(va.sum()), "n_train": int(tr.sum()), "val_prompts": len(set(groups[va])),
                     "train_prompts": len(set(groups[tr])), "prompt_overlap": len(overlap),
                     "val_classes": int(vc.size), "val_min_per_class": int(vc.min()), "val_max_per_class": int(vc.max())})
    assert (pd.Series(fold).groupby(groups).nunique() == 1).all()

    # 與 Part D 實際使用的 fold 逐篇比對（只讀 partD 的已提交結果）
    d_rows = []
    for k in range(5):
        p = REPO / "partD" / "outputs" / "phase3" / "full_finetuning" / f"fold_{k + 1}" / "validation_predictions.csv"
        d_rows.append(pd.read_csv(p, dtype={"id": str})[["id"]].assign(fold=k))
    d = pd.concat(d_rows).set_index("id").fold
    matches_d = bool((d.reindex(df.id).to_numpy() == fold).all())
    assert matches_d, "與 Part D full_finetuning 的 fold 不一致"

    info = {"fold_source": FOLD_GIT_SOURCE, "fold_file_sha256": FOLD_FILE_SHA256,
            "identical_to_git_source": git_identical, "matches_partD_validation_predictions": matches_d,
            "fold_ids": "0-4 (Part D fold_1..fold_5)", "n_docs": len(df), "per_fold": rows}
    return fold, info


def verdict(ci_low_pp: float, ci_high_pp: float, folds_improved: int, n_folds: int = 5) -> str:
    """SUBMISSION_RULE.md 第 2 節。"""
    if ci_low_pp > 0 and folds_improved >= 4:
        return "可靠改善"
    if ci_high_pp < 0 and (n_folds - folds_improved) >= 4:
        return "可靠變差"
    return "無法判定"


def environment() -> dict:
    import sklearn
    env = {"python": platform.python_version(), "platform": platform.platform(), "n_cpu": os.cpu_count(),
           "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__}
    try:
        import torch
        env["torch"] = torch.__version__
    except ImportError:
        pass
    try:
        env["git_commit"] = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True,
                                           text=True).stdout.strip()
        env["git_branch"] = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--abbrev-ref", "HEAD"],
                                           capture_output=True, text=True).stdout.strip()
    except Exception:
        pass
    return env


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                    encoding="utf-8")


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S %z")
