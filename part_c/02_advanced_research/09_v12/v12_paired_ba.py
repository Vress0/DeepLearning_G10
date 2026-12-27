"""Paired OOF diagnostic for one 18-class, five-fold replay. Python 3.9+, NumPy."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np

FIELDS = "id prompt_id fold true_model before after".split()

def diagnose(path, draws=3000, seed=20261220):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        names = reader.fieldnames or []
        if not set(FIELDS).issubset(names) or len(set(names)) != len(names):
            raise ValueError("Missing or duplicate headers. Required: " + ", ".join(FIELDS))
        rows = []
        seen, prompt_fold = set(), {}
        for row in reader:
            if None in row:
                raise ValueError(f"Malformed CSV row at line {reader.line_num}")
            item = [(row[k] or "").strip() for k in FIELDS]
            ident, prompt, fold = item[:3]
            if not all(item) or ident in seen or prompt_fold.setdefault(prompt, fold) != fold:
                raise ValueError(f"Blank, duplicate ID or prompt split across folds at line {reader.line_num}")
            seen.add(ident)
            rows.append(item)
    labels = sorted({r[3] for r in rows})
    folds = sorted(set(prompt_fold.values()))
    if len(labels) != 18 or len(folds) != 5:
        raise ValueError("One replay must have 18 true classes and exactly five folds.")
    ix = {c: i for i, c in enumerate(labels)}
    prompts = sorted(prompt_fold)
    pi = {p: i for i, p in enumerate(prompts)}
    # For each question and true class: n, correct before, correct after, fixes, harms.
    tab = np.zeros((len(prompts), len(labels), 5), dtype=np.int64)
    pairs = Counter()
    transitions = Counter()
    for _, p, _, y, a, b in rows:
        if a not in ix or b not in ix:
            raise ValueError("Unknown predicted class. Use exact label names.")
        tab[pi[p], ix[y]] += [1, a == y, b == y, a != y and b == y, a == y and b != y]
        if b != y:
            pairs[y,b] += 1
        if a != b:
            transitions[y,a,b] += 1
    n, start, end, fixes, harms = tab.sum(axis=0).T
    scale = 100.0 / (len(labels) * n)
    delta = float((scale * (end - start)).sum())
    rng = np.random.default_rng(seed)
    blocks = [np.array([pi[p] for p in prompts if prompt_fold[p] == fold]) for fold in folds]
    boot = []
    for _ in range(draws):
        sample = np.concatenate([rng.choice(block, size=len(block), replace=True) for block in blocks])
        m, s, e = tab[sample].sum(axis=0).T[:3]
        if np.all(m > 0):
            boot.append(float(100 * np.mean((e - s) / m)))
    ci = np.quantile(boot, [.025,.975]).tolist() if len(boot) >= 0.95 * draws else None
    return {
        "n": len(rows), "prompts": len(prompts), "folds": folds,
        "before_BA": float(np.mean(start/n)), "after_BA": float(np.mean(end/n)),
        "fixes": int(fixes.sum()), "harms": int(harms.sum()),
        "delta_pp": delta, "paired_prompt_CI95_pp": ci,
        "valid_draws": len(boot), "requested_draws": draws, "seed": seed,
        "oracle_restore_harms_only_pp": float((scale*harms).sum()),
        "per_class": {c: {"n": int(n[i]), "fixes": int(fixes[i]), "harms": int(harms[i]),
                          "pp_per_correct": float(scale[i]),
                          "net_pp": float((fixes[i]-harms[i])*scale[i])} for i,c in enumerate(labels)},
        "remaining_errors": sorted(
            [{"true": y, "pred": b, "count": count, "oracle_pp": float(count*scale[ix[y]])}
             for (y,b),count in pairs.items()], key=lambda x: -x["oracle_pp"]),
        "changed": [{"true": y, "before": a, "after": b, "count": count}
                    for (y,a,b),count in transitions.most_common()]
    }

if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python3 v12_paired_ba.py replay.csv > diagnostic.json")
    print(json.dumps(diagnose(sys.argv[1]), ensure_ascii=False, indent=2, allow_nan=False))
