#!/usr/bin/env python3
"""
Collect MPADMM-Net experiment outputs into one machine-readable file
(_dev/paper_data.json) that build_paper.js consumes when rendering the .docx.

Sources (each optional; a missing directory is skipped, not fatal):

  outputs/<main>/            main LOOCV run  -> Table 1, Table 2, Table 3(stats)
  outputs/ablation_K*/       depth ablation  -> Table 4 (unrolling depth)

The main run directory is chosen by --main (default: outputs/ibsr_all).  To put
the real IBSR numbers into the paper, run the experiment with
--out ./outputs/ibsr_results and then

    python _dev/collect_results.py --main outputs/ibsr_results
    NODE_PATH=$(npm root -g) node _dev/build_paper.js
"""
import argparse
import csv
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DST = HERE / "paper_data.json"

# ------------------------------------------------------------------ schema
METHOD_ORDER = ["ADMM-K2", "ADMM-K4", "ADMM-K8", "MPADMM-Net", "U-Net", "PottsMGNet"]

METHOD_LABELS = {
    "ADMM-K2": "Classical ADMM (K = 2)",
    "ADMM-K4": "Classical ADMM (K = 4)",
    "ADMM-K8": "Classical ADMM (K = 8)",
    "MPADMM-Net": "MPADMM-Net (K = 8)",
    "U-Net": "U-Net",
    "PottsMGNet": "PottsMGNet",
}

# rows of the full metric table (metric key -> display label)
FULL_ROWS = [
    ("dice_CSF", "Dice CSF"), ("dice_GM", "Dice GM"), ("dice_WM", "Dice WM"),
    ("iou_CSF", "IoU CSF"), ("iou_GM", "IoU GM"), ("iou_WM", "IoU WM"),
    ("sen_CSF", "Sensitivity CSF"), ("sen_GM", "Sensitivity GM"), ("sen_WM", "Sensitivity WM"),
    ("spe_CSF", "Specificity CSF"), ("spe_GM", "Specificity GM"), ("spe_WM", "Specificity WM"),
    ("hd95_CSF", "HD95 CSF"), ("hd95_GM", "HD95 GM"), ("hd95_WM", "HD95 WM"),
    ("assd_CSF", "ASSD CSF"), ("assd_GM", "ASSD GM"), ("assd_WM", "ASSD WM"),
]

PAIR_METRICS = ["dice_CSF", "dice_GM", "dice_WM",
                "iou_CSF", "iou_GM", "iou_WM",
                "sen_CSF", "sen_GM", "sen_WM",
                "hd95_CSF", "hd95_GM", "hd95_WM",
                "assd_CSF", "assd_GM", "assd_WM"]


def read_cases(path):
    """Read results_per_case.csv -> list of dicts (strings)."""
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def agg(rows, method, metric):
    """mean / sample-std over subjects for one method & metric, or None."""
    vals = []
    for r in rows:
        if r.get("method") != method:
            continue
        raw = r.get(metric, "")
        try:
            v = float(raw)
        except (TypeError, ValueError):
            continue
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return None
    a = np.asarray(vals, dtype=float)
    return [float(a.mean()), float(a.std(ddof=1)) if a.size > 1 else 0.0]


def load_extras(path):
    """params / inference time from stats.json -> {method: {...}} or {}."""
    try:
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        return d.get("extras", {}) or {}
    except Exception:
        return {}


def load_paired(path):
    try:
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        return d.get("paired_vs_mpadmm", {}) or {}
    except Exception:
        return {}


def build_main(main_dir):
    case_csv = main_dir / "results_per_case.csv"
    if not case_csv.exists():
        print(f"[warn] {case_csv} not found -- Table 1/2 will be empty", file=sys.stderr)
        return None, None, None, None
    rows = read_cases(case_csv)
    present = [m for m in METHOD_ORDER if any(r.get("method") == m for r in rows)]

    extras = load_extras(main_dir / "stats.json")
    paired = load_paired(main_dir / "stats.json")

    main = {}
    full = {k: {} for k, _ in FULL_ROWS}
    for m in present:
        d = {}
        for key in ("dice_CSF", "dice_GM", "dice_WM"):
            d[key] = agg(rows, m, key)
        dm = [x for x in (d["dice_CSF"], d["dice_GM"], d["dice_WM"])]
        if all(x is not None for x in dm):
            d["mean_dice"] = float(np.mean([x[0] for x in dm]))
        else:
            d["mean_dice"] = None
        e = extras.get(m, {})
        d["params"] = int(e.get("params", 0)) if e.get("params") is not None else None
        t = e.get("time_per_slice")
        d["time_ms"] = round(1000.0 * t, 1) if isinstance(t, (int, float)) else None
        main[m] = d
        for key, _ in FULL_ROWS:
            full[key][m] = agg(rows, m, key)

    return present, main, full, paired


def build_ablation(pattern):
    """Scan outputs/ablation_K*/ and return rows sorted by K."""
    out = []
    for d in sorted(glob.glob(str(pattern))):
        dp = Path(d)
        m = re.search(r"ablation_K(\d+)", dp.name)
        if not m:
            continue
        K = int(m.group(1))
        case_csv = dp / "results_per_case.csv"
        if not case_csv.exists():
            continue
        rows = read_cases(case_csv)
        cand = [x for x in ("MPADMM-Net", "mpadmm", "MPADMM") if any(r.get("method") == x for r in rows)]
        if not cand:
            continue
        method = cand[0]
        extras = load_extras(dp / "stats.json").get(method, {})
        params = int(extras.get("params", 0)) if extras.get("params") is not None else 5 * K + 20
        d_csf = agg(rows, method, "dice_CSF")
        d_gm = agg(rows, method, "dice_GM")
        d_wm = agg(rows, method, "dice_WM")
        mean_dice = float(np.mean([d_csf[0], d_gm[0], d_wm[0]])) if all(
            x is not None for x in (d_csf, d_gm, d_wm)) else None
        out.append({
            "K": K, "dice_CSF": d_csf, "dice_GM": d_gm, "dice_WM": d_wm,
            "mean_dice": mean_dice, "params": params,
        })
    out.sort(key=lambda r: r["K"])
    return out


def jsonable(o):
    """Recursively replace non-finite floats with None so JSON.parse accepts it."""
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, bool):
        return o
    if isinstance(o, float):
        return o if np.isfinite(o) else None
    if isinstance(o, np.floating):
        f = float(o)
        return f if np.isfinite(f) else None
    if isinstance(o, np.integer):
        return int(o)
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default="outputs/ibsr_all",
                    help="main run directory (relative to the project root)")
    ap.add_argument("--ablation-glob", default="outputs/ablation_K*",
                    help="glob for the depth-ablation directories")
    args = ap.parse_args()

    main_dir = (ROOT / args.main).resolve() if not Path(args.main).is_absolute() else Path(args.main)
    present, m_main, m_full, m_paired = build_main(main_dir)
    if not present:
        print("[error] no methods found in the main run", file=sys.stderr)
        return 1

    abl = build_ablation(ROOT / args.ablation_glob)

    data = {
        "source_main": str(main_dir),
        "methods": present,
        "labels": {m: METHOD_LABELS.get(m, m) for m in present},
        "main": m_main,
        "full": m_full,
        "full_rows": [{"key": k, "label": lbl} for k, lbl in FULL_ROWS],
        "ablation": abl,
        "paired": m_paired,
    }
    with open(DST, "w", encoding="utf-8") as fh:
        json.dump(jsonable(data), fh, indent=1)

    print(f"wrote {DST}")
    print(f"  main dir : {main_dir}")
    print(f"  methods  : {', '.join(present)}")
    print(f"  ablation : K = {[r['K'] for r in abl]}")
    for m in present:
        d = data["main"][m]
        md = f"{d['mean_dice']:.3f}" if d["mean_dice"] is not None else "n/a"
        print(f"    {m:<12} mean Dice={md}  params={d['params']}  t={d['time_ms']} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
