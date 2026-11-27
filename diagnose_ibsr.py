"""
Diagnose an IBSR installation *before* running a full experiment.

    python diagnose_ibsr.py --root ./data/IBSR_nifti_stripped
    python diagnose_ibsr.py --root ./data/IBSR_nifti_stripped --show 4 --save diagnose.png
    python diagnose_ibsr.py --root ./data/IBSR_nifti_stripped --label-map 3:1,2:2,1:3

For every subject it prints

  * the volume shapes and voxel spacing,
  * the integer codes present in the label volume and their voxel counts,
  * the mean normalised T1 intensity of every code,
  * the tissue mapping inferred from those intensities
    (brightest code -> WM, then GM, darkest -> CSF), and
  * the mapping that will actually be used (``used`` column); with
    ``--label-map`` the manual mapping takes precedence.

If the inferred mapping looks wrong for your copy, lock it down explicitly and
pass the *same* mapping to the training script, e.g.

    python diagnose_ibsr.py --root ./data/IBSR_nifti_stripped --label-map 3:1,2:2,1:3
    python run_ibsr_experiments.py --root ./data/IBSR_nifti_stripped \
        --label-map 3:1,2:2,1:3 --out ./outputs/ibsr_results

The spec is a comma separated list of ``CODE:PHASE`` pairs, where ``CODE`` is
the integer stored in the ``segTRI`` volume and ``PHASE`` is the canonical
tissue id: ``0`` background, ``1`` CSF, ``2`` GM, ``3`` WM.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

# Windows/Anaconda guard, see run_ibsr_experiments.py for the full comment.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data.ibsr_loader import (list_subjects, diagnose_subject,
                              load_subject_slices, parse_label_map,
                              PHASE_NAMES)


DEFAULT_IBSR_ROOT = os.environ.get("IBSR_ROOT", "./data/IBSR_nifti_stripped")


def parse_args():
    p = argparse.ArgumentParser(description="Diagnose an IBSR installation.")
    p.add_argument("--root", type=str, default=DEFAULT_IBSR_ROOT,
                   help="IBSR root, e.g. ./data/IBSR_nifti_stripped "
                        "(default: the IBSR_ROOT env var, else "
                        "./data/IBSR_nifti_stripped)")
    p.add_argument("--slice-axis", type=int, default=-1,
                   help="through-plane axis; -1 auto-detects from spacing "
                        "(default, works for both (256,256,128) and "
                        "(256,128,256) IBSR layouts)")
    p.add_argument("--min-brain-voxels", type=int, default=300)
    p.add_argument("--show", type=int, default=3,
                   help="how many subjects to visualise (0 = none)")
    p.add_argument("--save", type=str, default="diagnose_ibsr.png")
    p.add_argument("--json", type=str, default="",
                   help="optional path to dump the full report as JSON")
    p.add_argument("--label-map", type=str, default="",
                   help="manual code:phase map, e.g. '3:1,2:2,1:3' "
                        "(0 bg, 1 CSF, 2 GM, 3 WM); empty = infer from intensity")
    return p.parse_args()


def _print_info(info):
    print("=" * 72)
    print(f"subject : {info.get('subject')}    dir: {info.get('dir')}")
    print(f"anatomy : {info.get('ana')}")
    print(f"labels  : {info.get('seg')}")
    print(f"shape   : {info.get('shape')}    spacing: {info.get('spacing')}")
    if "error" in info:
        print(f"  !! {info['error']}")
        return
    codes = info.get("codes", [])
    vc, mi = info.get("voxel_counts", {}), info.get("mean_intensity", {})
    names = info.get("used_names", info.get("inferred_names", {}))
    src = info.get("label_map_source", "intensity")
    print(f"  label-map source: {src}")
    print(f"  {'code':>5}{'voxels':>13}{'meanT1':>10}   used")
    for c in codes:
        print(f"  {c:>5}{vc.get(c, 0):>13,}{mi.get(c, 0.0):>10.3f}   "
              f"{names.get(c, '-')}")


def main():
    args = parse_args()
    if not os.path.isdir(args.root):
        sys.exit("[ERROR] IBSR root not found: " + str(args.root) + "\n"
                 "        请把 --root 指向包含 IBSR_01, IBSR_02 ... 子文件夹的那一层目录，\n"
                 "        或在 PyCharm 的 Parameters 里填: --root ./data/IBSR_nifti_stripped")
    label_map = parse_label_map(args.label_map)
    if label_map:
        print(f"manual label map: {label_map}  "
              f"({ {k: PHASE_NAMES[v] for k, v in label_map.items()} })")

    subjects = list_subjects(args.root)
    print(f"found {len(subjects)} subject(s) under {args.root}")

    reports = []
    for sid, d in subjects:
        info = diagnose_subject(d, label_map=label_map)
        info["subject"] = sid
        reports.append(info)
        _print_info(info)

    if args.json:
        with open(args.json, "w") as f:
            json.dump(reports, f, indent=2)
        print(f"\nwrote JSON report to {args.json}")

    if args.show > 0:
        _make_figure(subjects[:args.show], args.slice_axis,
                     args.min_brain_voxels, args.save, label_map)
        print(f"wrote figure to {args.save}")


def _make_figure(subjects, slice_axis, min_brain_voxels, path, label_map=None):
    rows = len(subjects)
    fig, axes = plt.subplots(rows, 3, figsize=(11, 3.4 * rows))
    if rows == 1:
        axes = np.asarray(axes).reshape(1, 3)

    cmap = plt.get_cmap("viridis")
    for r, (sid, d) in enumerate(subjects):
        try:
            slices, meta = load_subject_slices(
                d, slice_axis=slice_axis, min_brain_voxels=min_brain_voxels,
                label_map=label_map, return_meta=True)
        except Exception as e:                       # keep the figure going
            axes[r, 0].text(0.5, 0.5, f"{sid}\n{e}", ha="center", va="center")
            for c in range(3):
                axes[r, c].axis("off")
            continue
        if not slices:
            for c in range(3):
                axes[r, c].axis("off")
            continue

        mid = slices[len(slices) // 2]
        img = np.asarray(mid["image"])[0]
        lab = np.asarray(mid["label"]).argmax(0)
        mask = np.asarray(mid["mask"])[0]

        axes[r, 0].imshow(img, cmap="gray")
        axes[r, 0].set_title(f"{sid}  T1 (slice {mid['slice_index']})")
        axes[r, 1].imshow(lab, cmap=cmap, vmin=0, vmax=3, interpolation="nearest")
        axes[r, 1].set_title("labels  (0 bg, 1 CSF, 2 GM, 3 WM)")
        axes[r, 2].imshow(img, cmap="gray")
        axes[r, 2].imshow(np.ma.masked_where(~mask.astype(bool), mask),
                          cmap="autumn", alpha=0.35)
        axes[r, 2].set_title(f"brain mask  (n_slices={meta['n_slices']})")
        for c in range(3):
            axes[r, c].axis("off")

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
