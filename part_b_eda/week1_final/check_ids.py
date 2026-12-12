"""B 第一週：依文章 ID 核對各組資料，從原文驗證兩種單字算法。"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
report = []


def check(name, errors):
    report.append(f"[{'FAIL' if errors else 'PASS'}] {name}，異常數 {int(errors)}")
    if errors:
        raise SystemExit("請修正上述問題後重新執行。")


# 1. 保留 ID 前導零，把空白字串也當成缺失值。
def read(file):
    data = pd.read_csv(ROOT / file, dtype=str).replace(r"^\s*$", pd.NA)
    return data.set_index("id")


def main():
    a = read("fold_assignments.csv")
    b = read("outputs/checkpoint2_length_features.csv")
    c = read("raw_stylo_features.csv")
    d = read("oof_predictions.csv").rename(columns={"true_model": "model"})
    train = read("../train.csv")
    expected = pd.read_csv(ROOT / "feature_definitions_cp2.csv")["feature"]

    # 2. 先確認每篇只有一列，再對照 A 的 ID，避免把不同文章拿來比較。
    check("A 筆數與 2,699 的差距", abs(len(a) - 2699))
    for name, table in [("A", a), ("B", b), ("C", c), ("D", d), ("原文", train)]:
        check(name + " 缺失或空白", table.isna().sum().sum() + table.index.isna().sum())
        check(name + " 重複 ID", table.index.duplicated().sum())
        check(name + " 缺少 ID", len(a.index.difference(table.index)))
        check(name + " 多出 ID", len(table.index.difference(a.index)))
        if name in ("B", "D", "原文"):
            for col in ["prompt_id", "model"]:
                check(name + " " + col, (table.loc[a.index, col] != a[col]).sum())

    # 3. 檢查欄位、數值與長度。C 沒有題號與模型標籤。
    check("C 定義應有 122 個不同特徵", len(expected) != 122 or expected.nunique() != 122)
    check("C 缺少欄位", len(set(expected) - set(c)))
    check("C 多出欄位", len(set(c) - set(expected)))
    report.append("C 欄位順序與定義檔" + ("一致" if list(c) == list(expected) else "不同"))
    c = c.apply(pd.to_numeric, errors="coerce")
    check("C 非數值", c.isna().sum().sum())
    check("C 無限值", c.abs().eq(float("inf")).sum().sum())
    b = b[["word_count", "char_count"]].apply(pd.to_numeric, errors="coerce")
    check("B 長度非正整數", (~((b > 0) & (b % 1 == 0))).sum().sum())

    # 4. 用同一批原文重算。B 依空白切分，C 用正規表示式辨識單字。
    text = train.loc[a.index, "text"]
    words_b = text.str.split().str.len()
    words_c = text.str.count(r"[A-Za-z0-9]+(?:[-'’][A-Za-z0-9]+)*")
    check("B 單字數重算", (b.loc[a.index, "word_count"] != words_b).sum())
    check("C 單字數重算", (c.loc[a.index, "n_words"] != words_c).sum())
    check("B 字元數重算", (b.loc[a.index, "char_count"] != text.str.len()).sum())
    check("C 字元數重算", (c.loc[a.index, "n_chars"] != text.str.len()).sum())
    diff = (words_b != words_c).sum()
    report.append(f"共 {len(a):,} 篇，字元數差異 0 篇，單字數差異 {diff:,} 篇（{diff/len(a):.2%}）。")


# 5. 遇到第一項異常就停止，成功或失敗都保存報告。
if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        report.append(f"[ERROR] {error}")
        raise
    finally:
        OUT.mkdir(exist_ok=True)
        result = "\n".join(report)
        print(result)
        (OUT / "week1_id_check.txt").write_text(result, encoding="utf-8")
