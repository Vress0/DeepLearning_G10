"""
範例 02：依 CP2 的 5-Fold GroupKFold，為每個 fold 產生「只用訓練折 fit」的文體向量，供 D 組模型直接讀取。

    .venv/bin/python examples/02_fold_safe_vectors.py --out outputs/stylo_vectors

輸出（由競賽資料衍生，請勿公開上傳）：
  raw_stylo_features.parquet 或 .csv   無狀態原始特徵（2,699 × 122），可重複使用
  fold{k}_featurizer.json              第 k 折只用訓練集 fit 的標準化參數
  fold{k}_stylo.npz                    train_idx / val_idx / fit_idx / es_idx / X_train / X_val（float32）
  full_train_featurizer.json           用全部訓練資料 fit：只用於最後對 Kaggle 測試集推論
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import _path
from stylo_kit import StyloFeaturizer, extract_raw
from stylo_kit.cv import iter_fold_splits, load_cp2_folds, make_outer_folds

ap = argparse.ArgumentParser()
ap.add_argument("--train", default=str(_path.FP / "name-that-llm" / "train.csv"))
ap.add_argument("--cp2-folds", default=str(_path.FP / "C_checkpoint2_feature_engineering" / "results" / "folds.csv"))
ap.add_argument("--out", default=str(_path.KIT / "outputs" / "stylo_vectors"))
args = ap.parse_args()

out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(args.train, dtype=str, keep_default_na=False)
raw = extract_raw(df.text)
raw.insert(0, "id", df.id.to_numpy())
raw.to_csv(out / "raw_stylo_features.csv", index=False)

fold = make_outer_folds(df.prompt_id)
if Path(args.cp2_folds).exists():
    assert (load_cp2_folds(args.cp2_folds, df.id) == fold).all(), "與 CP2 的 fold 不一致"
    print("fold 與 CP2 results/folds.csv 完全相同 ✔")

R = raw.drop(columns="id")
for s in iter_fold_splits(df.prompt_id.to_numpy(), fold):
    fz = StyloFeaturizer().fit(R.iloc[s.train_idx])            # 只用外層訓練集
    fz.save_json(out / f"fold{s.fold}_featurizer.json")
    np.savez_compressed(out / f"fold{s.fold}_stylo.npz", train_idx=s.train_idx, val_idx=s.val_idx,
                        fit_idx=s.fit_idx, es_idx=s.es_idx,
                        X_train=fz.transform(R.iloc[s.train_idx]), X_val=fz.transform(R.iloc[s.val_idx]),
                        feature_names=np.array(fz.feature_names_out_))
    print(f"fold {s.fold}: train {len(s.train_idx)}（其中 early-stopping {len(s.es_idx)}）／val {len(s.val_idx)}，"
          f"{fz.n_features_out_} 維")

StyloFeaturizer().fit(R).save_json(out / "full_train_featurizer.json")
print("已輸出到", out)
