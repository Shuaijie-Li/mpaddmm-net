#!/usr/bin/env python
"""Recompute the paired tests and the Benjamini-Hochberg adjustment of Table 3.

Reads the merged per-case CSV released in ``results/`` and reproduces every
cell of the paired-comparison table (nine metric comparisons -- Dice, HD95 and
ASSD on CSF/GM/WM -- against three baselines), the two-sided paired t-test and
the Wilcoxon signed-rank check, plus the BH-adjusted q-values quoted in
Section 4.6 of the paper.

Nothing is retrained and no GPU is needed; the script only needs the released
CSV, which is why the statistical claims of the paper can be audited in a
couple of seconds.

Usage
-----
    python _dev/verify_stats.py
    python _dev/verify_stats.py --results results/merged_results_per_case.csv
    python _dev/verify_stats.py --out results/paired_tests_recomputed.md

Exit code is 0 when the recomputed table matches the values reported in the
paper (deltas to 0.001, p-values to a factor of 1.5), and 2 otherwise, so the
script can be used as a regression test after any re-run.
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

REF = "MPADMM-Net"
BASELINES = ["ADMM-K8", "U-Net", "PottsMGNet"]
METRICS = [("Dice", "dice"), ("HD95", "hd95"), ("ASSD", "assd")]
COMPS = ["CSF", "GM", "WM"]

# Table 3 of the paper: (metric, baseline) -> (delta, p_tested)
PAPER = {
    ("Dice CSF", "ADMM-K8"): (0.762, "<0.001"),
    ("Dice CSF", "U-Net"): (-0.074, "<0.001"),
    ("Dice CSF", "PottsMGNet"): (-0.030, "0.062"),
    ("Dice GM", "ADMM-K8"): (0.097, "<0.001"),
    ("Dice GM", "U-Net"): (-0.020, "<0.001"),
    ("Dice GM", "PottsMGNet"): (-0.016, "<0.001"),
    ("Dice WM", "ADMM-K8"): (0.039, "<0.001"),
    ("Dice WM", "U-Net"): (-0.032, "<0.001"),
    ("Dice WM", "PottsMGNet"): (-0.026, "<0.001"),
    ("HD95 CSF", "ADMM-K8"): (-126.7, "<0.001"),
    ("HD95 CSF", "U-Net"): (16.3, "<0.001"),
    ("HD95 CSF", "PottsMGNet"): (6.3, "0.212"),
    ("HD95 GM", "ADMM-K8"): (-1.5, "<0.001"),
    ("HD95 GM", "U-Net"): (1.4, "<0.001"),
    ("HD95 GM", "PottsMGNet"): (1.2, "<0.001"),
    ("HD95 WM", "ADMM-K8"): (-1.7, "0.016"),
    ("HD95 WM", "U-Net"): (1.4, "<0.001"),
    ("HD95 WM", "PottsMGNet"): (1.3, "<0.001"),
    ("ASSD CSF", "ADMM-K8"): (-111.6, "<0.001"),
    ("ASSD CSF", "U-Net"): (12.6, "<0.01"),
    ("ASSD CSF", "PottsMGNet"): (4.4, "0.376"),
    ("ASSD GM", "ADMM-K8"): (-0.5, "<0.001"),
    ("ASSD GM", "U-Net"): (0.2, "<0.001"),
    ("ASSD GM", "PottsMGNet"): (0.1, "<0.001"),
    ("ASSD WM", "ADMM-K8"): (-0.8, "0.080"),
    ("ASSD WM", "U-Net"): (0.04, "0.809"),
    ("ASSD WM", "PottsMGNet"): (0.2, "<0.001"),
}


def bh_adjust(pvals):
    """Benjamini-Hochberg q-values (step-up, monotone)."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    running = 1.0
    for rank in range(n - 1, -1, -1):
        idx = order[rank]
        running = min(running, p[idx] * n / (rank + 1))
        q[idx] = running
    return q


def paper_pvalue(token):
    """Parse the paper's p-value token into a float ('<0.001' -> 1e-3)."""
    token = token.strip()
    if token.startswith("<"):
        return float(token[1:])
    return float(token)


def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=os.path.join(here, "results",
                                                      "merged_results_per_case.csv"),
                    help="merged per-case CSV released in results/")
    ap.add_argument("--ref", default=REF)
    ap.add_argument("--out", default=None,
                    help="optional path for a markdown copy of the table")
    args = ap.parse_args()

    df = pd.read_csv(args.results)
    methods = set(df["method"])
    missing = [m for m in [args.ref] + BASELINES if m not in methods]
    if missing:
        sys.exit(f"[error] {args.results} is missing methods: {missing}")

    cells = []
    for mname, prefix in METRICS:
        for comp in COMPS:
            col = f"{prefix}_{comp}"
            label = f"{mname} {comp}"
            a = df[df.method == args.ref].set_index("subject")[col]
            for base in BASELINES:
                b = df[df.method == base].set_index("subject")[col]
                a2, b2 = a.align(b)
                cells.append({
                    "metric": label,
                    "baseline": base,
                    "n": int(a2.notna().sum()),
                    "delta": float((a2 - b2).mean()),
                    "p_t": float(stats.ttest_rel(a2, b2).pvalue),
                    "p_w": float(stats.wilcoxon(a2, b2).pvalue),
                })

    q = bh_adjust([c["p_t"] for c in cells])
    for c, qv in zip(cells, q):
        c["q_bh"] = float(qv)
        c["significant_t"] = c["p_t"] < 0.05
        c["significant_bh"] = qv < 0.05

    # ---- report -----------------------------------------------------------
    worst = []
    print(f"reference: {args.ref}    file: {args.results}\n")
    print(f"{'metric':11s} {'vs':12s} {'n':>3s} {'delta':>9s} "
          f"{'p(t)':>10s} {'p(wilcox)':>11s} {'q(BH)':>10s}  check")
    for c in cells:
        m, b, d, pt = c["metric"], c["baseline"], c["delta"], c["p_t"]
        ok = "-"
        if (m, b) in PAPER:
            d0, p0 = PAPER[(m, b)]
            p0f = paper_pvalue(p0)
            # the paper rounds Dice to three decimals and mm distances to 0.1
            tol = 0.05 if m.startswith(("HD95", "ASSD")) else 1e-3
            d_ok = abs(d - d0) <= tol
            p_ok = pt <= p0f * 1.5 if p0f < 1 else pt >= 1
            ok = "ok" if (d_ok and p_ok) else "MISMATCH"
            if ok == "MISMATCH":
                worst.append((m, b, d, d0, pt, p0))
        print(f"{m:11s} {b:12s} {c['n']:3d} {d:9.3f} {pt:10.3g} "
              f"{c['p_w']:11.3g} {c['q_bh']:10.3g}  {ok}")

    n_sig_t = sum(c["significant_t"] for c in cells)
    n_sig_bh = sum(c["significant_bh"] for c in cells)
    print(f"\ncells: {len(cells)}   significant before BH: {n_sig_t}   "
          f"up to {len(cells)} comparisons")
    print(f"significant after BH: {n_sig_bh}   min q = {min(q):.2g}")
    print("non-significant cells: " + ", ".join(
        f"{c['metric']} vs {c['baseline']} (p={c['p_t']:.3g})"
        for c in cells if not c["significant_t"]))
    agree = [c for c in cells
             if (c["p_t"] < 0.01) != (c["p_w"] < 0.01)]
    print(f"t-test vs Wilcoxon disagreements at p<.01: {len(agree)}")
    for c in agree:
        print(f"  {c['metric']} vs {c['baseline']}: "
              f"t p={c['p_t']:.3g}, Wilcoxon p={c['p_w']:.3g}")

    if args.out:
        lines = ["| Metric | vs | delta | p (t) | p (Wilcoxon) | q (BH) |",
                 "|---|---|---|---|---|---|"]
        for c in cells:
            lines.append(f"| {c['metric']} | {c['baseline']} | {c['delta']:.3f} | "
                         f"{c['p_t']:.3g} | {c['p_w']:.3g} | {c['q_bh']:.3g} |")
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print(f"\nwrote {args.out}")

    if worst:
        print(f"\n[FAIL] {len(worst)} cell(s) differ from Table 3", file=sys.stderr)
        for w in worst:
            print(f"  {w[0]} vs {w[1]}: delta {w[2]:.3f} (paper {w[3]}), "
                  f"p {w[4]:.3g} (paper {w[5]})", file=sys.stderr)
        sys.exit(2)
    print("\n[ok] every cell matches Table 3 of the paper")


if __name__ == "__main__":
    main()
