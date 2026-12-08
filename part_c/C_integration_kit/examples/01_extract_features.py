"""
範例 01：原始文章 → 文體特徵向量（最基本的 API）

    .venv/bin/python examples/01_extract_features.py

本範例的句子是自行撰寫的示範文字，不是競賽資料。
"""
import tempfile
from pathlib import Path

import _path  # noqa: F401
from stylo_kit import ALL_FEATURES, StyloFeaturizer, extract_features, extract_raw

train_texts = [
    "The bridge didn't collapse—engineers had reinforced it twice. Still, the city closed it for a week.",
    "Rivers shape valleys slowly; over millions of years, however, the change is dramatic.",
    "It’s easy to overlook fungi. Yet they recycle nutrients, connect roots, and feed entire forests.",
    "A good lens bends light precisely — and that precision is what makes modern microscopes possible.",
    "Markets react to news quickly: prices adjust, traders rebalance, and volatility eventually fades.",
    "Satellites don't just take pictures. They relay signals, measure sea levels, and track storms.",
]
new_texts = ["Glaciers retreat when summers warm—a trend that’s now visible from orbit."]

# 1) 單篇 → dict（122 個原始特徵，無狀態，不需要 fit）
f = extract_features(new_texts[0])
print("單篇原始特徵數：", len(f))
print({k: round(f[k], 3) for k in ["n_words", "p_emdash", "has_sq_curly", "has_sq_straight", "style_apostrophe", "mattr50"]})

# 2) 多篇 → DataFrame（欄位順序固定為 ALL_FEATURES）
raw = extract_raw(train_texts)
assert list(raw.columns) == ALL_FEATURES
print("extract_raw:", raw.shape)

# 3) 標準化向量：fit 只能用訓練資料（在交叉驗證中＝該 fold 的訓練集）
fz = StyloFeaturizer().fit(train_texts)
vec = fz.transform(new_texts)
print(f"StyloFeaturizer：{fz.n_features_out_} 維（訓練資料中的常數欄已移除），dtype={vec.dtype}，shape={vec.shape}")
print("前 5 個欄位名稱：", list(fz.get_feature_names_out()[:5]))

# 4) 存成 JSON，推論時載入（Kaggle 上不需要重新 fit）
with tempfile.TemporaryDirectory() as d:
    p = Path(d) / "stylo_featurizer.json"
    fz.save_json(p)
    fz2 = StyloFeaturizer.load_json(p)
    assert (fz2.transform(new_texts) == vec).all()
    print("JSON 存取後結果相同 ✔")
print("\n注意：這裡只有 6 篇示範文章，標準化統計量沒有意義；實際使用請在每個 fold 的訓練集上 fit。")
