#!/usr/bin/env python3
"""
Merge a revision run into the original per-case table and rebuild the paper
statistics (Table 1 / Table 2 means, Table 3 paired tests with BH).

Typical use -- only the U-Net rows change, everything else is reused:

    python _dev/merge_revision.py ^
        --base outputs/ibsr_results/results_per_case.csv ^
        --replace "U-Net=outputs/fair_unet/results_per_case.csv" ^
        --out-dir outputs/revision_v1

Adding the same-budget scalar-only ablation row:

    ... --replace "MPADMM-Scalar=outputs/scalar_matched/results_per_case.csv"

What it does
------------
1. Reads the original table and every replacement table.
2. Checks that each replacement covers exactly the same subjects, that no value
   is missing / non-finite, and that the columns match the base table.
3. Writes ``merged_results_per_case.csv`` with the replacements swapped in
   (methods absent from the base table are appended at the end).
4. Prints Table 1 (Dice), Table 2 (all six metrics) and Table 3 (paired
   Wilcoxon tests against MPADMM-Net) as CSV + Markdown, with Benjamini-Hochberg
   adjusted p-values over the whole 30-test family
   (6 metric families x 5 baselines).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

CLASSES = ["CSF", "GM", "WM"]
FAMILIES = ["dice", "iou", "sen", "spe", "hd95", "assd"]
KEYS = [f"{f}_{c}" for f in FAMILIES for c in CLASSES]
KEY_ORDER = ([f"dice_{c}" for c in CLASSES] + [f"iou_{c}" for c in CLASSES]
             + [f"sen_{c}" for c in CLASSES] + [f"spe_{c}" for c in CLASSES]
             + [f"hd95_{c}" for c in CLASSES] + [f"assd_{c}" for c in CLASSES])
RAW_ORDER = ["method", "subject"] + KEY_ORDER


def read_table(path: Path) -> Dict[str, Dict[str, Dict[str, float]]]:
    """-> {method: {subject: {metric: value}}}"""
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    with open(path, newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        for row in rd:
            m, s = row["method"], row["subject"]
            rec = {}
            for k in KEY_ORDER:
                v = row.get(k, "")
                try:
                    rec[k] = float(v)
                except (TypeError, ValueError):
                    rec[k] = float("nan")
            out.setdefault(m, {})[s] = rec
    return out


def wilcoxon(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import wilcoxon as _w
    if a.size < 6:
        return float("nan")
    if np.allclose(a, b):
        return 1.0
    try:
        return float(_w(a, b).pvalue)
    except Exception:
        return float("nan")


def ttest(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import ttest_rel
    try:
        return float(ttest_rel(a, b).pvalue)
    except Exception:
        return float("nan")


def bh(pvals: List[float]) -> List[float]:
    """Benjamini-Hochberg adjusted p-values; NaNs are kept and excluded."""
    idx = [i for i, p in enumerate(pvals) if p == p]
    m = len(idx)
    if m == 0:
        return list(pvals)
    order = sorted(idx, key=lambda i: pvals[i])
    adj = [float("nan")] * len(pvals)
    prev = 1.0
    for rank, i in enumerate(reversed(order), start=1):
        k = m - rank + 1
        val = min(prev, pvals[i] * m / k)
        adj[i] = val
        prev = val
    return adj


def mean_std(vals: np.ndarray) -> str:
    if vals.size == 0 or not np.isfinite(vals).any():
        return "n/a"
    v = vals[np.isfinite(vals)]
    sd = v.std(ddof=1) if v.size > 1 else 0.0
    return f"{v.mean():.3f}±{sd:.3f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--replace", action="append", default=[],
                    metavar="NAME=PATH",
                    help="swap one method's rows for a fresh run (repeatable)")
    ap.add_argument("--out-dir", default="outputs/revision_v1")
    ap.add_argument("--ref", default="MPADMM-Net", help="reference method")
    ap.add_argument("--allow-subset", action="store_true",
                    help="accept replacements that cover fewer subjects")
    args = ap.parse_args()

    base = read_table(Path(args.base))
    subjects = sorted({s for m in base.values() for s in m})
    print(f"[base] {args.base}  methods={list(base)}  subjects={len(subjects)}")

    merged = {m: dict(v) for m, v in base.items()}
    for spec in args.replace:
        if "=" not in spec:
            sys.exit(f"[error] --replace must be NAME=PATH, got {spec!r}")
        name, p = spec.split("=", 1)
        tbl = read_table(Path(p))
        if name not in tbl:
            if len(tbl) == 1:
                name, tbl = list(tbl.keys())[0], tbl   # single-method file
            else:
                sys.exit(f"[error] method {name!r} not in {p}")
        rows = tbl[name]
        miss = [s for s in subjects if s not in rows]
        if miss and not args.allow_subset:
            sys.exit(f"[error] {p} is missing subjects {miss}")
        for s, rec in rows.items():
            nan = [k for k, v in rec.items() if not math.isfinite(v)]
            if nan:
                sys.exit(f"[error] {p}: subject {s} has non-finite {nan}")
        merged[name] = {s: rows[s] for s in rows}
        print(f"[replace] {name} <- {p}  ({len(rows)} subjects)")

    order = [m for m in base if m in merged] + [m for m in merged if m not in base]
    for m in order:
        got = {s for s in subjects if s in merged[m]}
        if got != set(subjects):
            sys.exit(f"[error] method {m} covers {len(got)}/{len(subjects)} subjects")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "merged_results_per_case.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(RAW_ORDER)
        for m in order:
            for s in subjects:
                wr.writerow([m, s] + [f"{merged[m][s][k]:.5f}" for k in KEY_ORDER])
    print(f"[write] {csv_path}")

    # ---------------- Table 1: Dice ----------------
    t1, t2 = [], []
    for m in order:
        cells, allv = [], []
        for c in CLASSES:
            v = np.array([merged[m][s][f"dice_{c}"] for s in subjects])
            allv.append(v)
            cells.append(mean_std(v))
        mean_dice = np.mean([v.mean() for v in allv])
        t1.append([m] + cells + [f"{mean_dice:.3f}"])
        cells2 = []
        for f in FAMILIES:
            for c in CLASSES:
                cells2.append(mean_std(np.array([merged[m][s][f"{f}_{c}"] for s in subjects])))
        t2.append([m] + cells2)

    # ---------------- Table 3: paired tests ----------------
    ref = args.ref
    if ref not in merged:
        sys.exit(f"[error] reference method {ref!r} missing")
    fam = lambda m, f: np.array(
        [np.mean([merged[m][s][f"{f}_{c}"] for c in CLASSES]) for s in subjects])
    pv, raw_rows = [], []
    others = [m for m in order if m != ref]
    for f in FAMILIES:
        a = fam(ref, f)
        for m in others:
            b = fam(m, f)
            pw, pt = wilcoxon(a, b), ttest(a, b)
            d = a.mean() - b.mean()
            raw_rows.append([ref, m, f, f"{d:+.4f}", f"{pt:.2e}", f"{pw:.2e}"])
            pv.append(pw)
    adj = bh(pv)
    for row, p in zip(raw_rows, adj):
        row.append(f"{p:.2e}")

    md = []
    md.append("# Merged revision tables\n")
    md.append(f"Base: `{args.base}`\n")
    md.append("## Table 1 (Dice, mean±std over subjects)\n")
    md.append("| Method | Dice CSF | Dice GM | Dice WM | Mean |")
    md.append("|---|---|---|---|---|")
    for r in t1:
        md.append("| " + " | ".join(r) + " |")
    md.append("\n## Table 2 (all metrics)\n")
    md.append("| Method | " + " | ".join(KEY_ORDER) + " |")
    md.append("|" + "---|" * (len(KEY_ORDER) + 1))
    for r in t2:
        md.append("| " + " | ".join(r) + " |")
    md.append(f"\n## Table 3 (paired vs {ref}; BH over {len(pv)} tests)\n")
    md.append("| Ref | Other | Family | Δ (ref-other) | p (t) | p (Wilcoxon) | p (BH) |")
    md.append("|---|---|---|---|---|---|---|")
    for r in raw_rows:
        md.append("| " + " | ".join(r) + " |")
    md_text = "\n".join(md) + "\n"
    (out_dir / "merged_tables.md").write_text(md_text, encoding="utf-8")

    stats = {"order": order, "subjects": subjects, "table1": t1,
             "pairs": [{"ref": r[0], "other": r[1], "family": r[2],
                        "delta": float(r[3]), "p_ttest": float(r[4]),
                        "p_wilcoxon": float(r[5]), "p_bh": float(r[6])}
                       for r in raw_rows]}
    (out_dir / "merged_stats.json").write_text(
        json.dumps(stats, indent=1), encoding="utf-8")

    print()
    print(md_text[:1500])
    print(f"[write] {out_dir/'merged_tables.md'}  and  merged_stats.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
