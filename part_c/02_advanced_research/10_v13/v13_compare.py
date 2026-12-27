"""Compare two label files against one fixed, labeled replay. Python 3.9+."""
import csv
import json
import sys
from collections import Counter, defaultdict
from math import isclose

PAIRS = {
    "gemini37_38": {"gemini-3.7-flash", "gemini-3.8-flash"},
    "gpt56_sol_terra": {"gpt-5.6-sol", "gpt-5.6-terra"},
}
KIMI = "kimi-k3"

def read_rows(path, fields):
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        if len(set(header)) != len(header) or not set(fields) <= set(header):
            raise ValueError(f"{path} must have unique headers including {fields}")
        out = {}
        for row in reader:
            values = [(row.get(k) or "").strip() for k in fields]
            if None in row or not all(values) or values[0] in out:
                raise ValueError(f"Invalid row, missing value or duplicate ID: {path} line {reader.line_num}")
            out[values[0]] = values[1:]
    return out

def compare(manifest, before, after):
    m = read_rows(manifest, ["id", "true_model", "source"])
    a = read_rows(before, ["id", "model"])
    b = read_rows(after,  ["id", "model"])
    if m.keys() != a.keys() or m.keys() != b.keys():
        raise ValueError("ID sets differ. Verify the replay; do not drop rows.")
    n = Counter(y for y, source in m.values())
    focus = {KIMI}.union(*PAIRS.values())
    if len(n) != 18 or not focus <= set(n):
        raise ValueError("Expected 18 true labels including all configured target classes.")
    groups = defaultdict(Counter)
    sources = defaultdict(Counter)
    transitions = defaultdict(Counter)
    by_class = defaultdict(Counter)
    for i, (y, src) in m.items():
        p, q = a[i][0], b[i][0]
        if p not in n or q not in n:
            raise ValueError(f"Unknown predicted label at {i}")
        weight = 100.0 / (18*n[y])
        if p == y and q == y:
            tag = "both_correct"
        elif q == y:
            tag = "fix"
        elif p == y:
            tag = "harm"
        else:
            tag = "both_wrong_same" if p == q else "both_wrong_different"
        buckets = [by_class[y], sources[src], groups["all"]]
        if y == KIMI:
            buckets.append(groups["kimi_true"])
        if KIMI in (p,q) and y != KIMI:
            buckets.append(groups["non_kimi_with_kimi_prediction"])
        if p != q:
            buckets.append(transitions[y,p,q])
        for name, pair in PAIRS.items():
            if y in pair and p in pair and y != p:
                buckets.append(groups[name+"_initial_swap_errors"])
            if p != q and {p,q} == pair:
                buckets.append(groups[name+"_direct_flips"])
        for row in buckets:
            row["rows"] += 1
            row["weight_pp"] += weight
            row[tag] += 1
            row["net_pp"] += weight * (int(q == y) - int(p == y))
            row["gained_pp"] += weight * int(tag == "fix")
            row["lost_pp"] += weight * int(tag == "harm")
    ba0 = sum((c["both_correct"]+c["harm"])/n[y] for y,c in by_class.items()) / 18
    ba1 = sum((c["both_correct"]+c["fix"])/n[y] for y,c in by_class.items()) / 18
    for y, c in by_class.items():
        c["recall_before"] = (c["both_correct"]+c["harm"])/n[y]
        c["recall_after"] = (c["both_correct"]+c["fix"])/n[y]
    for name in PAIRS:
        for suffix in ("_initial_swap_errors","_direct_flips"):
            if not groups[name+suffix]:
                groups[name+suffix].update(rows=0, weight_pp=0.0, net_pp=0.0)
    for block in (by_class, sources):
        if not isclose(sum(c["net_pp"] for c in block.values()), 100*(ba1-ba0), abs_tol=1e-9):
            raise ArithmeticError("BA decomposition failed")
    return {
        "baseline_BA": ba0, "candidate_BA": ba1, "delta_pp": 100*(ba1-ba0),
        "class": dict(by_class), "source_contribution_to_global_BA": dict(sources),
        "overlapping_diagnostics":dict(groups),
        "transitions": [{"true": y, "before": p, "after": q, **v}
            for (y,p,q), v in sorted(transitions.items(),key=lambda kv:-abs(kv[1]["net_pp"]))]
    }

if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("Usage: python3 v13_compare.py manifest.csv baseline.csv candidate.csv")
    print(json.dumps(compare(*sys.argv[1:]), ensure_ascii=False, indent=2, allow_nan=False))
