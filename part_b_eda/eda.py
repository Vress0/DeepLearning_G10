"""Name That LLM｜B：基礎資料分析與長度特徵。將 train.csv 放在本檔旁執行。"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parent
TRAIN = ROOT / "train.csv"
OUT = ROOT / "outputs"
KEYS = ["id", "prompt_id", "model"]
LENGTHS = ["word_count", "char_count"]


def save_plot(fig, name):
    """統一設定五張圖的輸出格式。"""
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=300, bbox_inches="tight")
    plt.close(fig)


def check_data(df):
    """缺失值和只含空白的字串分開統計。"""
    print(f"資料筆數：{len(df)}，模型：{df.model.nunique()}，Prompt：{df.prompt_id.nunique()}")
    print("欄位名稱：", df.columns.tolist())
    print(df.head())
    print("各欄位缺失值：\n", df.isna().sum())
    for col in df.columns:
        blanks = df[col].dropna().astype(str).str.strip().eq("").sum()
        print(f"{col} 空白字串：{blanks}")
    print("重複 ID：", df["id"].duplicated().sum())
    print("完全相同的文章：", df["text"].duplicated().sum())
    print("重複的 Prompt × 模型組合：", df.duplicated(["prompt_id", "model"]).sum())
    if df["text"].isna().any():
        raise ValueError("text 欄位有缺失，請先檢查原文。")


def analyze_counts(df):
    """先算每個模型與題目的篇數，再找出缺少的題目和模型組合。"""
    models = df["model"].value_counts().sort_values()
    prompts = df.groupby("prompt_id").size()
    distribution = prompts.value_counts().sort_index()
    print("各模型樣本數：\n", models)
    models.rename("passage_count").rename_axis("model").to_csv(OUT / "model_counts.csv", encoding="utf-8-sig")
    prompts.rename("passage_count").to_csv(OUT / "prompt_counts.csv", encoding="utf-8-sig")
    for count, n in distribution.items():
        print(f"{n} 個 Prompt 各有 {count} 篇回答")

    coverage = pd.crosstab(df["prompt_id"], df["model"])
    for prompt, row in coverage.iterrows():
        for model in row[row == 0].index:
            print(f"Prompt：{prompt}，缺少模型：{model}")
    if coverage.gt(0).all().all():
        print("所有 Prompt 都涵蓋全部模型")

    fig, ax = plt.subplots(figsize=(11, 8))
    bars = ax.barh(models.index, models.values, color="#3282A0")
    ax.bar_label(bars, padding=4)
    ax.set(title="Number of Passages by Model", xlabel="Number of passages", ylabel="Model")
    ax.set_xlim(0, models.max() * 1.12)
    save_plot(fig, "model_counts.png")

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(distribution.index.astype(str), distribution.values, width=0.6, color="#3282A0")
    ax.bar_label(bars, padding=4)
    ax.set(title="Number of Responses per Prompt", xlabel="Responses per prompt", ylabel="Number of prompts")
    ax.set_ylim(0, distribution.max() * 1.15)
    save_plot(fig, "prompt_distribution.png")


def analyze_lengths(features):
    """統計整體長度，並依各模型的單字數中位數排列箱型圖。"""
    summary = features[LENGTHS].describe()
    print("文章長度統計：\n", summary.round(2))
    summary.to_csv(OUT / "length_summary.csv", encoding="utf-8-sig")

    # 兩張直方圖只差在欄位、標題和組距。
    for col, label, step in [("word_count", "Word count", 20), ("char_count", "Character count", 100)]:
        values = features[col]
        bins = range(0, int(values.max()) + step + 1, step)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.hist(values, bins=list(bins), color="#3282A0", edgecolor="white")
        median = values.median()
        ax.axvline(median, color="#D97732", linestyle="--", linewidth=2, label=f"Median: {median:g}")
        ax.set(title=label.title() + " Distribution", xlabel=label, ylabel="Number of passages")
        ax.legend()
        save_plot(fig, f"{col}_histogram.png")

    groups = features.groupby("model")["word_count"]
    stats = groups.agg(["count", "mean", "median", "min", "max"])
    stats["q1"] = groups.quantile(0.25)
    stats["q3"] = groups.quantile(0.75)
    stats = stats.sort_values("median")
    print("各模型單字數統計：\n", stats.round(2))
    stats.to_csv(OUT / "model_length_summary.csv", encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(12, 9))
    sns.boxplot(data=features, x="word_count", y="model", order=stats.index.tolist(),
                color="#8EC1D0", width=0.6, whis=1.5, fliersize=3, ax=ax)
    ax.set(title="Word Count by Model (Sorted by Median)", xlabel="Word count", ylabel="Model")
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    save_plot(fig, "model_word_count_boxplot.png")


def validate_and_save(features, raw):
    """逐列核對原始資料。即使失敗也會留下驗證報告。"""
    lengths = features[LENGTHS]
    checks = {
        "輸出筆數與原始資料一致": len(features) == len(raw),
        "文章 ID 唯一": features["id"].is_unique,
        "ID、Prompt 與模型標籤逐列一致": features[KEYS].equals(raw[KEYS]),
        "所有輸出欄位無缺失值": not features.isna().any().any(),
        "識別欄位與標籤無空白字串": all(
            features[col].astype(str).str.strip().ne("").all() for col in KEYS
        ),
        "長度皆為正整數": lengths.gt(0).all().all() and lengths.mod(1).eq(0).all().all(),
        "單字數與原始文字重新計算結果一致": features["word_count"].equals(raw["text"].map(lambda t: len(t.split()))),
        "字元數與原始文字重新計算結果一致": features["char_count"].equals(raw["text"].map(len)),
    }
    lines = [
        "Checkpoint 2：B 部分特徵驗證", f"資料筆數：{len(features)}",
        f"模型數：{features['model'].nunique()}", f"Prompt 數：{features['prompt_id'].nunique()}", "",
    ]
    for name, passed in checks.items():
        result = "PASS" if passed else "FAIL"
        lines.append(f"[{result}] {name}")
    report = "\n".join(lines)
    print(report)
    (OUT / "checkpoint2_validation.txt").write_text(report, encoding="utf-8")
    if not all(checks.values()):
        raise ValueError("驗證未通過，請查看本次報告。既有特徵檔可能是舊版。")
    # 保留兩個舊檔名，讓其他組員的程式可以沿用。
    for name in ["length_features.csv", "checkpoint2_length_features.csv"]:
        features.to_csv(OUT / name, index=False, encoding="utf-8-sig")


def main():
    OUT.mkdir(exist_ok=True)
    raw = pd.read_csv(TRAIN)
    check_data(raw)
    analyze_counts(raw)

    # 原始資料保持不變，另建特徵表。單字依空白切分，字元包含空白與標點。
    features = raw[KEYS].copy()
    features["word_count"] = raw["text"].str.split().str.len()
    features["char_count"] = raw["text"].str.len()
    validate_and_save(features, raw)
    analyze_lengths(features)
    print("特徵檔前五列：\n", features.head().to_string(index=False))
    print("輸出資料夾：", OUT)


if __name__ == "__main__":
    main()
