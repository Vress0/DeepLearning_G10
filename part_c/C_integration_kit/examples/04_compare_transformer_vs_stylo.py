"""
範例 04：Transformer vs. Transformer + Stylometric 對照實驗（凍結 embedding 協定）

需要 D 組提供：對 train.csv 每一篇文章的固定向量
  embeddings.npy  shape (N, d)，float
  ids.csv         一欄 `id`，與 embeddings 的列一一對應（順序不必和 train.csv 相同，會依 id 對齊）

正式執行（結果寫到 --out，不會寫入 CP1／CP2 資料夾）：
  .venv/bin/python examples/04_compare_transformer_vs_stylo.py --embeddings D_emb.npy --ids D_ids.csv --out runs/d_model_x

流程測試（合成隨機 embedding；**不寫任何結果檔**，畫面上的分數沒有任何意義）：
  .venv/bin/python examples/04_compare_transformer_vs_stylo.py --smoke
"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import _path
from stylo_kit import extract_raw
from stylo_kit.cv import load_cp2_folds, make_outer_folds
from stylo_kit.experiment import HeadTrainConfig, run_frozen_embedding_comparison

ap = argparse.ArgumentParser()
ap.add_argument("--train", default=str(_path.FP / "name-that-llm" / "train.csv"))
ap.add_argument("--cp2-folds", default=str(_path.FP / "C_checkpoint2_feature_engineering" / "results" / "folds.csv"))
ap.add_argument("--embeddings"); ap.add_argument("--ids")
ap.add_argument("--out")
ap.add_argument("--seeds", default="0,1,2")
ap.add_argument("--device", default="cpu")
ap.add_argument("--include-gated", action="store_true", help="另外加入 T2（gated 融合）")
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()

df = pd.read_csv(args.train, dtype=str, keep_default_na=False)
fold = make_outer_folds(df.prompt_id)
if Path(args.cp2_folds).exists():
    assert (load_cp2_folds(args.cp2_folds, df.id) == fold).all(), "fold 與 CP2 不一致"

if args.smoke:
    print("=" * 78 + "\nSMOKE TEST：合成隨機 embedding，只檢查程式流程；分數沒有意義，不寫入任何檔案。\n" + "=" * 78)
    emb = np.random.default_rng(0).normal(size=(len(df), 32)).astype(np.float32)
    cfg = HeadTrainConfig(max_epochs=3, patience=2, seeds=(0,), device=args.device)
else:
    if not (args.embeddings and args.ids and args.out):
        ap.error("正式執行需要 --embeddings、--ids、--out（或使用 --smoke）")
    emb_raw = np.load(args.embeddings)
    ids = pd.read_csv(args.ids, dtype=str)["id"]
    if len(ids) != len(emb_raw) or ids.duplicated().any():
        raise ValueError("ids 與 embeddings 列數不同或有重複 id")
    pos = pd.Series(np.arange(len(ids)), index=ids)
    missing = set(df.id) - set(ids)
    if missing:
        raise ValueError(f"{len(missing)} 篇訓練文章沒有 embedding")
    emb = emb_raw[pos.loc[df.id].to_numpy()].astype(np.float32)
    cfg = HeadTrainConfig(seeds=tuple(int(s) for s in args.seeds.split(",")), device=args.device)
if args.include_gated:
    cfg.conditions["T2_transformer_stylo_gated"] = "gated"

raw = extract_raw(df.text)                     # 無狀態；標準化在每個 fold 內只用訓練集 fit
t0 = time.time()
rc = run_frozen_embedding_comparison(emb, raw, df.model.to_numpy(), df.prompt_id.to_numpy(), fold, cfg)
summary = rc.summary()
cmp = pd.DataFrame([rc.compare("T0_transformer", c) for c in cfg.conditions if c != "T0_transformer"])
print(summary.round(4).to_string(index=False))
print(cmp[["from", "to", "fold_diff_mean_pp", "folds_improved", "ci95_low_pp", "ci95_high_pp"]].round(2).to_string(index=False))

if args.smoke:
    print("SMOKE TEST 完成（未寫檔）。")
else:
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rc.rows).to_csv(out / "fold_metrics_all_seeds.csv", index=False)
    rc.fold_table().to_csv(out / "fold_metrics_ensemble.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    cmp.to_csv(out / "comparison_vs_T0.csv", index=False)
    pd.DataFrame({"id": df.id, "prompt_id": df.prompt_id, "fold": fold, "true_model": df.model,
                  **{f"pred_{c}": rc.oof(c) for c in cfg.conditions}}).to_csv(out / "oof_predictions.csv", index=False)
    (out / "run_config.json").write_text(json.dumps({
        "date": time.strftime("%Y-%m-%d %H:%M:%S %z"), "embeddings": args.embeddings, "embedding_dim": int(emb.shape[1]),
        "head_config": rc.config, "cv": "outer GroupKFold(5, shuffle, 42) by prompt_id = CP2 folds; "
        "early stopping on GroupKFold(5, shuffle, 42) first split inside outer train",
        "python": platform.python_version(), "torch": torch.__version__, "runtime_sec": round(time.time() - t0, 1),
    }, ensure_ascii=False, indent=2, default=str))
    print("結果已寫入", out)
