"""Build a synthetic IBSR-like tree so the loader can be validated offline.

Creates
    <ROOT>/IBSR_01/IBSR_01_ana_strip.nii.gz
    <ROOT>/IBSR_01/IBSR_01_segTRI_ana.nii.gz
    ... (4 subjects)
plus a macOS resource-fork decoy ``._IBSR_01_ana_strip.nii`` that the loader
must ignore.

IBSR_03 deliberately uses the *reversed* label order (1=WM, 2=GM, 3=CSF) so the
intensity-based mapping inference gets exercised.
"""

import os
import numpy as np
import nibabel as nib

ROOT = os.environ.get(
    "FAKE_IBSR_ROOT",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fake_ibsr"),
)
SHAPE = (64, 64, 40)


def make_brain(seed=0):
    rng = np.random.default_rng(seed)
    H, W, Z = SHAPE
    yy, xx, zz = np.meshgrid(np.arange(H), np.arange(W), np.arange(Z), indexing="ij")
    cy, cx, cz = H / 2, W / 2, Z / 2
    ry, rx, rz = H * 0.40, W * 0.40, Z * 0.42
    rad = np.sqrt(((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 + ((zz - cz) / rz) ** 2)
    brain = rad < 1.0
    label = np.zeros(SHAPE, np.uint8)
    label[brain & (rad > 0.70)] = 1          # outer rim  -> CSF
    label[brain & (rad > 0.40) & (rad <= 0.70)] = 2   # middle -> GM
    label[brain & (rad <= 0.40)] = 3         # core      -> WM
    img = np.zeros(SHAPE, np.float32)
    img[brain & (rad > 0.70)] = 0.20
    img[brain & (rad > 0.40) & (rad <= 0.70)] = 0.55
    img[brain & (rad <= 0.40)] = 0.85
    img = img + rng.normal(0, 0.02, SHAPE)
    img = np.clip(img, 0, 1)
    return (img * 1000).astype(np.int16), label


def main():
    os.makedirs(ROOT, exist_ok=True)
    for i in range(1, 5):
        img, label = make_brain(seed=i)
        # canonical coding: 1=CSF, 2=GM, 3=WM
        lab = label.copy()
        if i == 3:
            # reversed coding: 1=WM, 2=GM, 3=CSF
            mapping = {1: 3, 2: 2, 3: 1}
            lab = np.zeros_like(label)
            for src, dst in mapping.items():
                lab[label == src] = dst

        d = os.path.join(ROOT, f"IBSR_{i:02d}")
        os.makedirs(d, exist_ok=True)
        aff = np.diag([1.5, 1.5, 1.5, 1.0])
        nib.save(nib.Nifti1Image(img, aff),
                 os.path.join(d, f"IBSR_{i:02d}_ana_strip.nii.gz"))
        nib.save(nib.Nifti1Image(lab.astype(np.uint8), aff),
                 os.path.join(d, f"IBSR_{i:02d}_segTRI_ana.nii.gz"))
        print(f"wrote subject IBSR_{i:02d}  (coding={'reversed' if i == 3 else 'canonical'})")

    # macOS resource-fork decoy that nibabel would choke on
    with open(os.path.join(ROOT, "IBSR_01", "._IBSR_01_ana_strip.nii"), "wb") as f:
        f.write(b"\x00\x01Mac resource fork, not a nifti file\x00")
    print("wrote decoy resource-fork file")


if __name__ == "__main__":
    main()
