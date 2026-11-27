"""
Segmentation metrics and statistical tests for the MPADMM-Net experiments.

Region-overlap metrics
    Dice, IoU (Jaccard), Sensitivity, Specificity
Boundary metrics
    HD95 (95th-percentile Hausdorff distance), ASSD (average symmetric surface
    distance) -- both computed in millimetres when a voxel spacing is given.
Statistics
    paired t-test and Wilcoxon signed-rank test across cases.

All routines work on 2-D binary masks (``[H, W]`` boolean arrays); the caller
loops over slices / classes, which keeps the implementation readable and lets
the same code serve 2-D and 3-D inputs.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi
from scipy import stats


# --------------------------------------------------------------------------- #
#  Region overlap
# --------------------------------------------------------------------------- #
def dice_binary(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-8) -> float:
    p, g = pred.astype(bool), gt.astype(bool)
    s = int(p.sum()) + int(g.sum())
    if s == 0:
        return 1.0
    inter = int(np.logical_and(p, g).sum())
    return float(2.0 * inter / (s + eps))


def iou_binary(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-8) -> float:
    p, g = pred.astype(bool), gt.astype(bool)
    union = int(np.logical_or(p, g).sum())
    if union == 0:
        return 1.0
    inter = int(np.logical_and(p, g).sum())
    return float(inter / (union + eps))


def confusion_binary(pred: np.ndarray, gt: np.ndarray) -> Tuple[int, int, int, int]:
    """Return ``(tp, fp, fn, tn)``."""
    p, g = pred.astype(bool), gt.astype(bool)
    tp = int(np.logical_and(p, g).sum())
    fp = int(np.logical_and(p, ~g).sum())
    fn = int(np.logical_and(~p, g).sum())
    tn = int(np.logical_and(~p, ~g).sum())
    return tp, fp, fn, tn


def sensitivity_binary(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-8) -> float:
    tp, _, fn, _ = confusion_binary(pred, gt)
    if tp + fn == 0:
        return 1.0
    return float(tp / (tp + fn + eps))


def specificity_binary(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-8) -> float:
    _, fp, _, tn = confusion_binary(pred, gt)
    if tn + fp == 0:
        return 1.0
    return float(tn / (tn + fp + eps))


# --------------------------------------------------------------------------- #
#  Boundary metrics
# --------------------------------------------------------------------------- #
def _border(mask: np.ndarray) -> np.ndarray:
    st = np.ones((3, 3), dtype=bool)
    er = ndi.binary_erosion(mask.astype(bool), structure=st, border_value=0)
    return mask.astype(bool) & ~er


def surface_distances(pred: np.ndarray, gt: np.ndarray,
                      spacing: Sequence[float] = (1.0, 1.0)) -> Tuple[np.ndarray, np.ndarray]:
    """Directed surface distances ``(gt -> pred, pred -> gt)`` in mm.

    Distances are obtained with the exact Euclidean distance transform, so the
    result does not depend on how densely the boundary is sampled.
    """
    p, g = pred.astype(bool), gt.astype(bool)
    pb, gb = _border(p), _border(g)
    if not pb.any() and not gb.any():
        return np.zeros(1), np.zeros(1)
    if not pb.any() or not gb.any():
        diag = float(np.hypot(p.shape[0] * spacing[0], p.shape[1] * spacing[1]))
        return np.array([diag]), np.array([diag])
    dt_g = ndi.distance_transform_edt(~gb, sampling=spacing)
    dt_p = ndi.distance_transform_edt(~pb, sampling=spacing)
    return dt_p[gb], dt_g[pb]          # (gt->pred, pred->gt)


def hd95_binary(pred: np.ndarray, gt: np.ndarray,
                spacing: Sequence[float] = (1.0, 1.0)) -> float:
    d_gp, d_pg = surface_distances(pred, gt, spacing)
    return float(max(np.percentile(d_gp, 95), np.percentile(d_pg, 95)))


def assd_binary(pred: np.ndarray, gt: np.ndarray,
                spacing: Sequence[float] = (1.0, 1.0)) -> float:
    d_gp, d_pg = surface_distances(pred, gt, spacing)
    return float(0.5 * (d_gp.mean() + d_pg.mean()))


# --------------------------------------------------------------------------- #
#  Per-slice / per-class evaluation
# --------------------------------------------------------------------------- #
def evaluate_slice(pred_labels: np.ndarray,
                   gt_onehot: np.ndarray,
                   classes: Sequence[int] = (1, 2, 3),
                   names: Optional[Sequence[str]] = None,
                   spacing: Sequence[float] = (1.0, 1.0),
                   mask: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Compute every metric for one slice.

    Parameters
    ----------
    pred_labels : [H, W] int array of predicted class indices (argmax).
    gt_onehot   : [N, H, W] one-hot ground truth.
    classes     : class indices to score (default CSF/GM/WM, background omitted).
    names       : human-readable class names (defaults to ``class{i}``).
    spacing     : in-plane voxel size in mm, for the boundary metrics.
    mask        : optional [H, W] region of interest.
    """
    res: Dict[str, float] = {}
    if mask is not None:
        mask = mask.astype(bool)
    for c in classes:
        name = names[c] if names is not None else f"class{c}"
        gt_c = gt_onehot[c] > 0.5
        pr_c = pred_labels == c
        if mask is not None:
            pr_c = pr_c & mask
            gt_c = gt_c & mask
        res[f"dice_{name}"] = dice_binary(pr_c, gt_c)
        res[f"iou_{name}"] = iou_binary(pr_c, gt_c)
        res[f"sen_{name}"] = sensitivity_binary(pr_c, gt_c)
        res[f"spe_{name}"] = specificity_binary(pr_c, gt_c)
        res[f"hd95_{name}"] = hd95_binary(pr_c, gt_c, spacing)
        res[f"assd_{name}"] = assd_binary(pr_c, gt_c, spacing)
    return res


def aggregate(rows: Iterable[Dict[str, float]],
              keys: Optional[Sequence[str]] = None) -> Dict[str, Tuple[float, float]]:
    """Mean / std of a list of metric dictionaries."""
    rows = list(rows)
    if not rows:
        return {}
    if keys is None:
        keys = list(rows[0].keys())
    out: Dict[str, Tuple[float, float]] = {}
    for k in keys:
        vals = np.array([r[k] for r in rows if k in r], dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            out[k] = (float("nan"), float("nan"))
        else:
            out[k] = (float(vals.mean()), float(vals.std(ddof=1) if vals.size > 1 else 0.0))
    return out


# --------------------------------------------------------------------------- #
#  Statistics
# --------------------------------------------------------------------------- #
def paired_ttest(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float]:
    """Two-sided paired t-test; ``(nan, nan)`` when undefined."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.size < 2 or np.allclose(a, b) or np.allclose(a - b, 0.0):
        return float("nan"), float("nan")
    t, p = stats.ttest_rel(a, b)
    return float(t), float(p)


def wilcoxon_test(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float]:
    """Two-sided Wilcoxon signed-rank test; ``(nan, nan)`` when undefined."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.size < 1 or np.allclose(a, b):
        return float("nan"), float("nan")
    try:
        s, p = stats.wilcoxon(a, b)
        return float(s), float(p)
    except Exception:
        return float("nan"), float("nan")


def fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "n.s."
    if p < 1e-3:
        return "p<0.001"
    return f"p={p:.3f}"
