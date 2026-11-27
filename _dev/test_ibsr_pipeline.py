"""Validate the IBSR pipeline (loader + metrics) on the synthetic IBSR tree."""

import os
import sys
import numpy as np

PROJ = "/home/user/workspace/10590546207875892456/MPADMM-Net"
sys.path.insert(0, PROJ)

from data.ibsr_loader import (list_subjects, diagnose_subject, IBSRSlicesDataset,
                              leave_one_out, load_subject_slices, PHASE_NAMES)
from metrics import (evaluate_slice, aggregate, hd95_binary, assd_binary,
                     dice_binary, iou_binary, sensitivity_binary, specificity_binary)

ROOT = "/home/user/workspace/10590546207875892456/_fake_ibsr"

print("=" * 70)
print("subjects:", list_subjects(ROOT))

print("\n-- per-subject diagnosis --")
for sid, d in list_subjects(ROOT):
    info = diagnose_subject(d)
    names = {int(k): PHASE_NAMES[int(v)] for k, v in info["inferred_map"].items()}
    print(f"{sid}: codes={info['codes']} counts={info['voxel_counts']}")
    print(f"     meanT1={ {k: round(v,3) for k,v in info['mean_intensity'].items()} }")
    print(f"     inferred={names}")

print("\n-- dataset --")
ds = IBSRSlicesDataset(ROOT)
print("total slices:", len(ds), " subjects:", ds.subject_ids)
s01 = [x for x in ds.samples if x["subject"] == "IBSR_01"]
s = s01[len(s01) // 2]
print("tensor shapes: image", tuple(np.asarray(s["image"]).shape),
      "label", tuple(np.asarray(s["label"]).shape),
      "mask", tuple(np.asarray(s["mask"]).shape))
lab = np.asarray(s["label"])
print("phase voxel counts:", lab.reshape(4, -1).sum(1).astype(int).tolist())
print("image range: [%.3f, %.3f]  mask sum=%d" %
      (float(s["image"].min()), float(s["image"].max()), int(s["mask"].sum())))

print("\n-- leave-one-out --")
for tr, te in leave_one_out(ds.subject_ids):
    print("  train:", tr, "  test:", te)

print("\n-- metrics sanity checks --")
g = np.zeros((20, 20), bool)
g[5:15, 5:15] = True
p_shift = np.zeros((20, 20), bool)
p_shift[7:17, 5:15] = True
print("perfect : dice=%.4f iou=%.4f hd95=%.2f assd=%.2f sen=%.3f spe=%.3f"
      % (dice_binary(g, g), iou_binary(g, g), hd95_binary(g, g), assd_binary(g, g),
         sensitivity_binary(g, g), specificity_binary(g, g)))
print("shift2  : dice=%.4f iou=%.4f hd95=%.2f assd=%.2f sen=%.3f spe=%.3f"
      % (dice_binary(p_shift, g), iou_binary(p_shift, g), hd95_binary(p_shift, g),
         assd_binary(p_shift, g), sensitivity_binary(p_shift, g),
         specificity_binary(p_shift, g)))
print("empty   : dice=%.4f (both empty -> 1.0)" % dice_binary(np.zeros((5, 5), bool),
                                                              np.zeros((5, 5), bool)))

print("\n-- evaluate_slice end-to-end on a real slice --")
sp = ds.metas[ds.subject_ids[0]]["plane_spacing"]
gt = np.asarray(s["label"])
pred = gt.argmax(0)                      # pretend prediction == GT
res = evaluate_slice(pred, gt, classes=(1, 2, 3),
                     names=["background", "CSF", "GM", "WM"], spacing=sp)
for k, v in res.items():
    print(f"   {k:<12} {v:.4f}")
agg = aggregate([res])
print("aggregated mean dice  CSF/GM/WM: %.3f %.3f %.3f" %
      (agg["dice_CSF"][0], agg["dice_GM"][0], agg["dice_WM"][0]))
print("\nALL CHECKS RAN")
