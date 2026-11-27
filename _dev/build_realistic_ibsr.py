"""Build a realistically *sized* fake IBSR tree for memory / pipeline checks.

The point is not realism of the anatomy but of the numbers that drive RAM:
  * volume shape (256, 128, 256) with spacing (0.9375, 1.5, 0.9375), i.e. the
    through-plane axis is axis 1 with 1.5 mm slice thickness, exactly like the
    reoriented ``IBSR_nifti_stripped`` release the user has;
  * three tissue intensities that mimic T1 (CSF ~0.24, GM ~0.54, WM ~0.85);
  * sulcal CSF labelled as GM, following the TRI annotation convention;
  * the classic code order 1 = CSF, 2 = GM, 3 = WM.

Usage::

    python _dev/build_realistic_ibsr.py --out ./_dev/fake_ibsr_big --subjects 3
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import nibabel as nib


def make_case(shape=(256, 128, 256), seed=0):
    rng = np.random.default_rng(seed)
    a, b, c = np.meshgrid(
        (np.arange(shape[0]) - shape[0] / 2) / (shape[0] / 2.6),
        (np.arange(shape[1]) - shape[1] / 2) / (shape[1] / 1.9),
        (np.arange(shape[2]) - shape[2] / 2) / (shape[2] / 2.6),
        indexing="ij",
    )
    r = np.sqrt(a ** 2 + b ** 2 + c ** 2)

    interior = r < 1.0
    wm_core = r < 0.42 + 0.05 * np.sin(3 * a)          # white matter core
    gm_shell = interior & ~wm_core                      # grey matter ribbon

    # ventricles: two elongated ellipsoids about the midline
    v1 = ((a + 0.34) / 0.20) ** 2 + (b / 0.72) ** 2 + ((c - 0.10) / 0.30) ** 2 < 1
    v2 = ((a - 0.34) / 0.20) ** 2 + (b / 0.72) ** 2 + ((c + 0.10) / 0.30) ** 2 < 1
    ventricles = (v1 | v2) & interior

    # sulci: thin folds carved into the grey matter ribbon (labelled GM in TRI)
    sulci = (np.sin(9 * np.arctan2(c, a)) ** 2 + np.sin(7 * b) ** 2) > 1.86
    sulci &= gm_shell

    seg = np.zeros(shape, dtype=np.int64)
    seg[gm_shell] = 2
    seg[wm_core & interior] = 3
    seg[ventricles] = 1
    seg[sulci] = 2

    # T1-like intensities, then a smooth bias field and Rician noise
    levels = {0: 0.02, 1: 0.24, 2: 0.54, 3: 0.85}
    t1 = np.zeros(shape, dtype=np.float32)
    for code, val in levels.items():
        t1[seg == code] = val
    bias = 1.0 + 0.12 * np.sin(2.1 * a) * np.cos(1.7 * c)
    t1 = t1 * bias
    noise = rng.normal(0, 0.02, shape).astype(np.float32)
    t1 = np.sqrt(np.maximum(t1 + noise, 0) ** 2 + noise ** 2)
    t1 = np.clip(t1, 0, 1).astype(np.float32)
    return t1, seg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="./_dev/fake_ibsr_big")
    ap.add_argument("--subjects", type=int, default=3)
    args = ap.parse_args()

    aff = np.diag([0.9375, 1.5, 0.9375, 1.0])
    for i in range(1, args.subjects + 1):
        sid = f"IBSR_{i:02d}"
        d = os.path.join(args.out, sid)
        os.makedirs(d, exist_ok=True)
        t1, seg = make_case(seed=i)
        nib.save(nib.Nifti1Image(t1, aff),
                 os.path.join(d, f"{sid}_ana_strip.nii.gz"))
        nib.save(nib.Nifti1Image(seg.astype(np.int16), aff),
                 os.path.join(d, f"{sid}_segTRI_ana.nii.gz"))
        # a macOS resource fork, to make sure the loader skips it
        with open(os.path.join(d, f"._{sid}_ana_strip.nii"), "wb") as f:
            f.write(b"\x00\x05\x16\x07garbage")
        print(f"wrote {d}  shape={t1.shape}  spacing=(0.9375, 1.5, 0.9375)")
    print("done ->", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
