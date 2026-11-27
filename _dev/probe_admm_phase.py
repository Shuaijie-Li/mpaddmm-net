"""Probe the classical ADMM baseline: how are the 4 phases assigned?

Compares the legacy linspace(0.1, 0.9) centroid initialisation against a
data-driven k-means initialisation, and reports the voxel counts each phase
receives after the remap_by_means() re-ordering.
"""
import sys, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from data.ibsr_loader import load_subject_slices
from admm_baseline import admm_segment, dice as admm_dice


def remap_by_means(pred, c):
    order = np.argsort(c)
    remap = np.empty_like(order)
    for rank, phase in enumerate(order):
        remap[phase] = rank
    return remap[pred]

FAKE = os.path.join(os.path.dirname(ROOT), "_fake_ibsr")


def kmeans_1d(x, k, iters=40, seed=0):
    rng = np.random.default_rng(seed)
    c = np.sort(rng.choice(np.unique(np.round(x, 3)), size=k, replace=False)).astype(np.float64)
    for _ in range(iters):
        d = np.abs(x[:, None] - c[None, :])
        a = d.argmin(1)
        for i in range(k):
            m = a == i
            if m.any():
                c[i] = x[m].mean()
    return np.sort(c)


def main():
    sub = sys.argv[1] if len(sys.argv) > 1 else "IBSR_01"
    d = os.path.join(FAKE, sub)
    slices, meta = load_subject_slices(d, slice_axis=-1, label_map=None,
                                       return_meta=True)
    n = len(slices)
    print(f"{sub}: {n} slices, meta keys: {sorted(meta.keys())}")
    probe = [slices[int(n * f)] for f in (0.35, 0.5, 0.65)]

    for j, s in enumerate(probe):
        f = np.asarray(s["image"])[0].astype(np.float64)
        gt = np.asarray(s["label"]).astype(np.int64)
        msk = np.asarray(s["mask"])[0] > 0.5
        gt = np.where(gt == 0, 0, gt)
        print(f"\n--- slice #{j}  ({s.get('index', '?')}) ---")
        print("  T1 range %.3f..%.3f  brain voxels %d" % (f.min(), f.max(), msk.sum()))
        print("  GT counts: " + "  ".join(
            f"c{kk}={int((gt == kk).sum())}" for kk in range(4)))

        for tag, cinit in (
            ("legacy linspace", np.linspace(0.1, 0.9, 4)),
            ("kmeans on slice", kmeans_1d(f.ravel(), 4)),
        ):
            _, v, c = admm_segment(f, n_phase=4, K=4, mu=5.0, beta=0.005,
                                   rho=2.0, eta=5.0, c_init=cinit)
            pred = remap_by_means(v.argmax(0), c)
            cnt = [int((pred == kk).sum()) for kk in range(4)]
            dice = admm_dice(pred, gt, 4)
            print(f"  [{tag:16s}] c={np.round(c, 3)}")
            print(f"      final c={np.round(c,3)}  pred counts={cnt}  init={np.round(cinit,3)}")
            print(f"      Dice bg/CSF/GM/WM = " + " ".join(f"{x:.3f}" for x in dice))


if __name__ == "__main__":
    main()
