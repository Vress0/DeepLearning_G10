from pathlib import Path
import pandas as pd

# 從 eda.py 所在的資料夾讀取 train.csv
project_dir = Path(__file__).resolve().parent
df = pd.read_csv(project_dir / "train.csv")

print("資料筆數：", len(df))
print("欄位名稱：", df.columns.tolist())
print("模型數量：", df["model"].nunique())
print("Prompt 數量：", df["prompt_id"].nunique())

print("\n前五筆資料：")
print(df.head())

import matplotlib.pyplot as plt

# 建立輸出資料夾
output_dir = project_dir / "outputs"
output_dir.mkdir(exist_ok=True)

# 一、資料品質檢查
print("\n=== 資料品質檢查 ===")

print("\n各欄位缺失值：")
print(df.isna().sum())

print("\n各欄位空白字串：")
for column in df.columns:
    blank_count = (
        df[column].dropna().astype(str).str.strip().eq("").sum()
    )
    print(f"{column}：{blank_count}")

print("\n重複 ID：", df["id"].duplicated().sum())
print("完全相同的文章：", df["text"].duplicated().sum())
print(
    "重複的 Prompt × 模型組合：",
    df.duplicated(["prompt_id", "model"]).sum()
)

# 二、各模型的樣本數
model_counts = df["model"].value_counts().sort_values()

print("\n=== 各模型樣本數 ===")
print(model_counts.to_string())

# 儲存統計表
model_counts.rename_axis("model").reset_index(
    name="passage_count"
).to_csv(
    output_dir / "model_counts.csv",
    index=False,
    encoding="utf-8-sig"
)

# 三、繪製水平長條圖
fig, ax = plt.subplots(figsize=(11, 8))

ax.barh(
    model_counts.index,
    model_counts.values,
    color="#3282A0"
)

ax.set_title("Number of Passages by Model")
ax.set_xlabel("Number of passages")
ax.set_ylabel("Model")
ax.set_xlim(0, model_counts.max() * 1.12)

# 在每根長條旁標示實際筆數
for i, count in enumerate(model_counts.values):
    ax.text(count + 1, i, str(count), va="center")

fig.tight_layout()

image_path = output_dir / "model_counts.png"
fig.savefig(image_path, dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"\n圖表已儲存：{image_path}")

# 四、分析每個 Prompt 的回答數
print("\n=== Prompt 分布 ===")

# 每個 Prompt 有多少篇文章
prompt_counts = df.groupby("prompt_id").size()

# 例如：有幾個 Prompt 各有 18 篇回答？
prompt_distribution = prompt_counts.value_counts().sort_index()

for passage_count, prompt_count in prompt_distribution.items():
    print(f"{prompt_count} 個 Prompt 各有 {passage_count} 篇回答")

# 儲存每個 Prompt 的回答數
prompt_counts.rename("passage_count").to_csv(
    output_dir / "prompt_counts.csv",
    encoding="utf-8-sig"
)

# 五、找出缺少的 Prompt × 模型組合
# 列：Prompt，欄：模型，值：該組合的文章數
coverage = pd.crosstab(df["prompt_id"], df["model"])

print("\n=== 缺少的 Prompt × 模型組合 ===")

missing_pairs = [
    (prompt_id, model)
    for prompt_id in coverage.index
    for model in coverage.columns
    if coverage.loc[prompt_id, model] == 0
]

if missing_pairs:
    for prompt_id, model in missing_pairs:
        print(f"Prompt：{prompt_id}，缺少模型：{model}")
else:
    print("所有 Prompt 都涵蓋全部模型")

# 六、繪製 Prompt 回答數分布
fig, ax = plt.subplots(figsize=(7, 5))

ax.bar(
    prompt_distribution.index.astype(str),
    prompt_distribution.values,
    color="#3282A0",
    width=0.6
)

ax.set_title("Number of Responses per Prompt")
ax.set_xlabel("Responses per prompt")
ax.set_ylabel("Number of prompts")
ax.set_ylim(0, prompt_distribution.max() * 1.15)

for i, count in enumerate(prompt_distribution.values):
    ax.text(i, count + 2, str(count), ha="center")

fig.tight_layout()

image_path = output_dir / "prompt_distribution.png"
fig.savefig(image_path, dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"\n圖表已儲存：{image_path}")

# 七、計算文章長度
print("\n=== 文章長度統計 ===")

assert df["text"].notna().all(), "text 欄位有缺失，請先檢查"

df["word_count"] = df["text"].str.split().str.len()
df["char_count"] = df["text"].str.len()

length_summary = df[["word_count", "char_count"]].describe()

print(length_summary.round(2).to_string())

# 儲存統計摘要
length_summary.to_csv(
    output_dir / "length_summary.csv",
    encoding="utf-8-sig"
)

# 儲存每篇文章的長度，方便後續分析
df[["id", "prompt_id", "model", "word_count", "char_count"]].to_csv(
    output_dir / "length_features.csv",
    index=False,
    encoding="utf-8-sig"
)

# 八、繪製單字數與字元數直方圖
settings = [
    ("word_count", "Word Count Distribution", "Word count", 20),
    ("char_count", "Character Count Distribution", "Character count", 100)
]

for column, title, xlabel, bin_width in settings:
    # 從 0 開始，以固定組距建立區間，並涵蓋最大值
    max_value = int(df[column].max())
    bins = list(range(0, max_value + bin_width + 1, bin_width))

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.hist(
        df[column],
        bins=bins,
        color="#3282A0",
        edgecolor="white"
    )

    # 用虛線標出中位數
    median_value = df[column].median()

    ax.axvline(
        median_value,
        color="#D97732",
        linestyle="--",
        linewidth=2,
        label=f"Median: {median_value:g}"
    )

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Number of passages")
    ax.legend()

    fig.tight_layout()

    image_path = output_dir / f"{column}_histogram.png"
    fig.savefig(image_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"\n圖表已儲存：{image_path}")

    import seaborn as sns

# 九、各模型的文章長度統計
print("\n=== 各模型單字數統計 ===")

model_length_summary = (
    df.groupby("model")["word_count"]
    .agg(
        count="count",
        mean="mean",
        median="median",
        min="min",
        max="max"
    )
)

# 補上第 25、75 百分位數
model_length_summary["q1"] = (
    df.groupby("model")["word_count"].quantile(0.25)
)
model_length_summary["q3"] = (
    df.groupby("model")["word_count"].quantile(0.75)
)

# 依中位數由小到大排序
model_length_summary = model_length_summary.sort_values("median")

print(model_length_summary.round(2).to_string())

model_length_summary.to_csv(
    output_dir / "model_length_summary.csv",
    encoding="utf-8-sig"
)

# 十、繪製各模型單字數箱型圖
fig, ax = plt.subplots(figsize=(12, 9))

sns.boxplot(
    data=df,
    x="word_count",
    y="model",
    order=model_length_summary.index.tolist(),
    color="#8EC1D0",
    width=0.6,
    whis=1.5,
    fliersize=3,
    ax=ax
)

ax.set_title("Word Count by Model (Sorted by Median)")
ax.set_xlabel("Word count")
ax.set_ylabel("Model")
ax.grid(axis="x", alpha=0.2)
ax.set_axisbelow(True)

fig.tight_layout()

image_path = output_dir / "model_word_count_boxplot.png"
fig.savefig(image_path, dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"\n圖表已儲存：{image_path}")

# 十一、Checkpoint 2：長度特徵輸出與驗證

# 重新讀取原始資料，作為核對依據
raw = pd.read_csv(project_dir / "train.csv")

feature_columns = [
    "id", "prompt_id", "model", "word_count", "char_count"
]
features = df[feature_columns].copy()

# 整數檢查：不能有小數或負數
length_columns = ["word_count", "char_count"]
length_values = features[length_columns]

checks = {
    "輸出筆數與原始資料一致":
        len(features) == len(raw),

    "文章 ID 唯一":
        features["id"].is_unique,

    "ID、Prompt 與模型標籤逐列一致":
        features[["id", "prompt_id", "model"]].reset_index(
            drop=True
        ).equals(
            raw[["id", "prompt_id", "model"]].reset_index(
                drop=True
            )
        ),

    "所有輸出欄位無缺失值":
        not features.isna().any().any(),

    "識別欄位與標籤無空白字串":
        all(
            features[col].astype(str).str.strip().ne("").all()
            for col in ["id", "prompt_id", "model"]
        ),

    "長度皆為正整數":
        bool(
            length_values.gt(0).all().all()
            and length_values.mod(1).eq(0).all().all()
        ),

    "單字數與原始文字重新計算結果一致":
        features["word_count"].reset_index(drop=True).equals(
            raw["text"].str.split().str.len().reset_index(drop=True)
        ),

    "字元數與原始文字重新計算結果一致":
        features["char_count"].reset_index(drop=True).equals(
            raw["text"].str.len().reset_index(drop=True)
        ),
}

report_lines = [
    "Checkpoint 2：B 部分特徵驗證",
    f"資料筆數：{len(features)}",
    f"模型數：{features['model'].nunique()}",
    f"Prompt 數：{features['prompt_id'].nunique()}",
    "",
]

for name, passed in checks.items():
    result = "PASS" if passed else "FAIL"
    report_lines.append(f"[{result}] {name}")

report_text = "\n".join(report_lines)

print("\n" + report_text)

# 無論成功或失敗，都留下檢查報告
(output_dir / "checkpoint2_validation.txt").write_text(
    report_text,
    encoding="utf-8"
)

# 檢查失敗時停止，避免交付有問題的新版檔案
assert all(checks.values()), "有檢查未通過，請查看驗證報告"

# 全部通過後輸出特徵
features.to_csv(
    output_dir / "checkpoint2_length_features.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n特徵檔已輸出：checkpoint2_length_features.csv")
print("\n特徵檔前五列：")
print(features.head().to_string(index=False))