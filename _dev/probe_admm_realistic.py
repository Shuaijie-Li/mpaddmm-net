"""Quantify the ADMM phase-initialisation defect on a realistic 4-tissue slice.

The phantom mimics the intensity profile measured on the real IBSR data
(`diagnose_ibsr.py` reports mean T1 of 0.24 / 0.54 / 0.85 for CSF / GM / WM with
an extra-cranial background at ~0), and it reproduces the TRI annotation
convention: the dark band of *sulcal* CSF just inside the brain boundary is
labelled GM, while only the ventricles carry the CSF label.

Compares the legacy ``linspace(0.1, 0.9)`` centroid initialisation with the new
data-driven k-means initialisation.
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from admm_baseline import admm_segment, init_centroids

SCORED = (1, 2, 3)


def phantom(H=128, W=128, noise=0.02, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W]
    cy, cx = H / 2, W / 2
    nrm = lambda y, x, ry, rx: ((y - cy) / ry) ** 2 + ((x - cx) / rx) ** 2

    brain = nrm(yy, xx, 52, 44) <= 1.0
    wm = nrm(yy, xx, 34, 27) <= 1.0
    gm = brain & ~wm
    sulc = brain & ~(nrm(yy, xx, 46, 38) <= 1.0)          # dark rim of sulcal CSF
    vent = (nrm(yy, xx - 5, 11, 6) <= 1.0) | (nrm(yy, xx + 5, 11, 6) <= 1.0)

    label = np.zeros((H, W), dtype=np.int64)
    label[gm] = 2
    label[wm] = 3
    label[sulc] = 2                                        # TRI: sulcal CSF -> GM
    label[vent & brain] = 1

    img = np.zeros((H, W))
    img[gm] = 0.54
    img[wm] = 0.85
    img[sulc] = 0.21                                        # genuinely dark on T1
    img[vent & brain] = 0.24
    img = np.clip(img + rng.normal(0, noise, img.shape), 0, 1)
    return img, label, brain


def remap_by_means(pred, c):
    order = np.argsort(c)
    remap = np.empty_like(order)
    for rank, phase in enumerate(order):
        remap[phase] = rank
    return remap[pred]


def dice_pc(pred, gt, k):
    a = pred == k
    b = gt == k
    u = a.sum() + b.sum()
    return 2.0 * (a & b).sum() / u if u else float("nan")


def main():
    img, gt, brain = phantom()
    print("phantom: CSF=%d GM=%d WM=%d voxels (brain=%d)"
          % ((gt == 1).sum(), (gt == 2).sum(), (gt == 3).sum(), brain.sum()))
    print("init centroids  legacy=%s  kmeans=%s"
          % (np.round(np.linspace(0.1, 0.9, 4), 3),
             np.round(init_centroids(img, 4, mask=brain), 3)))

    for tag, method in (("legacy linspace", "linspace"), ("kmeans (new)", "kmeans")):
        t0 = time.time()
        _, v, c = admm_segment(img, n_phase=4, K=8, mu=5.0, beta=0.005,
                               rho=2.0, eta=5.0, init_method=method)
        pred = remap_by_means(v.argmax(0), c)
        d = [dice_pc(pred, gt, k) for k in SCORED]
        cnt = [int((pred == k).sum()) for k in SCORED]
        print(f"[{tag:16s}] c={np.round(c,3)}  predCSF={cnt[0]} "
              f"(GT={(gt==1).sum()}, x{cnt[0]/max((gt==1).sum(),1):.1f})")
        print(f"    Dice CSF={d[0]:.3f}  GM={d[1]:.3f}  WM={d[2]:.3f}  "
              f"mean={np.nanmean(d):.3f}   ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
