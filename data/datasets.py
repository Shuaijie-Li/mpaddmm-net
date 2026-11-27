"""Synthetic multi-phase image dataset.

Generates random piecewise-constant images with N regions:
  * a set of ellipses / blobs with random centres/radii are composed
    using a Potts-style label map,
  * each region i is assigned a random greylevel c_i,
  * Gaussian noise + optional bias field are added.
This avoids the need for any external dataset to run a training demo.
"""

import numpy as np
import torch
from torch.utils.data import Dataset


def _random_blob_mask(H: int, W: int, n_blobs=(3, 8)):
    yy, xx = np.mgrid[0:H, 0:W]
    label = np.zeros((H, W), dtype=np.int64)
    n = np.random.randint(n_blobs[0], n_blobs[1] + 1)
    for i in range(1, n + 1):
        cy, cx = np.random.randint(0, H), np.random.randint(0, W)
        ry = np.random.randint(H // 8, H // 2)
        rx = np.random.randint(W // 8, W // 2)
        ang = np.random.rand() * np.pi
        ys = (yy - cy) * np.cos(ang) + (xx - cx) * np.sin(ang)
        xs = -(yy - cy) * np.sin(ang) + (xx - cx) * np.cos(ang)
        ell = (ys / max(ry, 1)) ** 2 + (xs / max(rx, 1)) ** 2 < 1.0
        label[ell] = i
    # relabel to 0..K-1
    uniq = np.unique(label)
    out = np.zeros_like(label)
    for j, v in enumerate(uniq):
        out[label == v] = j
    return out, len(uniq)


def make_sample(H=128, W=128, n_phase=4, noise_std=0.08, bias=False, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    label, _ = _random_blob_mask(H, W)
    # assign to n_phase bins by random quantisation if there are more blobs than phases
    # (this keeps total phases exactly n_phase which matches our network output)
    if label.max() + 1 > n_phase:
        # coarsen by random merging into n_phase groups
        remap = rng.integers(0, n_phase, size=label.max() + 1)
        label = remap[label]
    # sort labels so that mean intensity is monotonic (stable semantics)
    c_true = np.sort(rng.uniform(0.05, 0.95, size=n_phase))
    img = c_true[label]
    if bias:
        # low-frequency multiplicative bias
        ky = np.linspace(-np.pi, np.pi, H); kx = np.linspace(-np.pi, np.pi, W)
        XX, YY = np.meshgrid(kx, ky)
        bias_field = 1.0 + 0.15 * np.sin(YY * 1.3) * np.cos(XX * 0.9)
        img = img * bias_field
    img = img + rng.normal(0, noise_std, size=img.shape)
    img = np.clip(img, 0.0, 1.0)
    # one-hot label
    onehot = (label[None] == np.arange(n_phase)[:, None, None]).astype(np.float32)
    # foreground mask (all-ones for synthetic, kept for interface compatibility)
    mask = np.ones((1, H, W), dtype=np.float32)
    return img.astype(np.float32), onehot, mask, c_true.astype(np.float32)


class SyntheticSegmentationDataset(Dataset):
    def __init__(self, n_samples=500, H=128, W=128, n_phase=4,
                 noise_std=(0.05, 0.15), bias_prob=0.3, seed=0):
        self.n_samples = n_samples
        self.H, self.W = H, W
        self.n_phase = n_phase
        self.noise_std = noise_std
        self.bias_prob = bias_prob
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        ns = self.rng.uniform(*self.noise_std)
        use_bias = self.rng.random() < self.bias_prob
        img, gt, mask, c_true = make_sample(
            self.H, self.W, self.n_phase, noise_std=ns, bias=use_bias, rng=self.rng)
        return {
            "image": torch.from_numpy(img[None]),       # [1,H,W]
            "label": torch.from_numpy(gt),              # [N,H,W] one-hot
            "mask": torch.from_numpy(mask),             # [1,H,W]
            "c": torch.from_numpy(c_true),              # [N]
        }


def load_ibsr_case(ana_path, seg_path=None, slice_axis=2, num_slices=15):
    """Optional IBSR loader (nibabel required).

    Returns a list of dicts {image, label(one-hot), mask}, one per slice,
    normalised to [0,1].
    """
    try:
        import nibabel as nib
    except ImportError as e:
        raise ImportError("nibabel is required to load IBSR data") from e
    vol = np.asarray(nib.load(str(ana_path)).dataobj).squeeze().astype(np.float32)
    vol = (vol - vol.min()) / (vol.max() - vol.min() + 1e-8)
    seg = None
    if seg_path is not None:
        seg = np.asarray(nib.load(str(seg_path)).dataobj).squeeze().astype(np.int64)
    # pick central slices
    Z = vol.shape[slice_axis]
    idx = np.linspace(Z // 4, 3 * Z // 4, num_slices, dtype=int) if num_slices > 0 else np.arange(Z)
    samples = []
    for z in idx:
        slc = np.take(vol, z, axis=slice_axis)
        m = (slc > 0.02).astype(np.float32)
        from scipy.ndimage import binary_erosion
        m = binary_erosion(m, iterations=2).astype(np.float32) + m
        m = (m > 0).astype(np.float32)
        if seg is not None:
            s = np.take(seg, z, axis=slice_axis)
            # map IBSR TRI labels to N phases
            # IBSR: 0=bg/csf(ventricles), 1=csf/gm boundary? 2=gm, 3=wm
            # We map to 4 phases: bg, csf, gm, wm by quantisation of intensity+label
            # (kept simple — users with custom label maps can modify here)
            gt = np.zeros((4,) + slc.shape, dtype=np.float32)
            gt[0] = (s == 0).astype(np.float32)
            gt[1] = ((s == 0) & (slc < 0.15)).astype(np.float32)  # dark CSF area
            gt[2] = (s == 2).astype(np.float32)
            gt[3] = (s == 3).astype(np.float32)
        else:
            gt = np.zeros((4,) + slc.shape, dtype=np.float32)
        samples.append({
            "image": torch.from_numpy(slc[None]),
            "label": torch.from_numpy(gt),
            "mask": torch.from_numpy(m[None]),
        })
    return samples
