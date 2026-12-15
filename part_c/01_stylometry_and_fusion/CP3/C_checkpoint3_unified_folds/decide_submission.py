"""
decide_submission.py — 依 SUBMISSION_RULE.md 第 1 節機械式判定提交模型（不做任何人工選擇）。

規則：S3 的 OOF BA ≥ S1 的 OOF BA → 提交 S3；否則提交 S1。
用語：S1 → S3 是否能寫「可靠改善」，另依第 2 節（CI 下界 > 0 且 ≥ 4/5 折改善），由 comparisons.csv 的 verdict 給出。
"""
from __future__ import annotations

import cp3_common as C

import pandas as pd


def main():
    rule_sha = C.require_rule()
    perf = pd.read_csv(C.RESULTS / "stacking" / "performance_summary.csv").set_index("key")
    cmp = pd.read_csv(C.RESULTS / "stacking" / "comparisons.csv")
    s1, s3 = float(perf.loc["S1_tfidf_stylo", "oof_ba"]), float(perf.loc["S3_soft_vote", "oof_ba"])
    choice = "S3_soft_vote" if s3 >= s1 else "S1_tfidf_stylo"
    row = cmp[(cmp["from"] == "S1_tfidf_stylo") & (cmp["to"] == "S3_soft_vote")].iloc[0]
    out = {
        "date_decided": C.now(), "submission_rule_sha256": rule_sha,
        "rule": "S3 OOF BA >= S1 OOF BA -> S3, else S1",
        "S1_oof_ba": s1, "S3_oof_ba": s3, "diff_pp": (s3 - s1) * 100, "submit": choice,
        "S1_to_S3_wording": {"verdict": row["verdict"], "ci95_low_pp": float(row["ci95_low_pp"]),
                             "ci95_high_pp": float(row["ci95_high_pp"]), "folds_improved": int(row["folds_improved"])},
    }
    C.write_json(C.RESULTS / "submission_decision.json", out)
    print(out)


if __name__ == "__main__":
    main()
