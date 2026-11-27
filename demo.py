"""
MPADMM-Net demo / evaluation script.

Loads a trained checkpoint and produces a visualisation grid on
  * held-out synthetic samples (default), or
  * NIfTI slices from IBSR (if --ibsr-root is given).

Outputs:
  outputs/demo_grid.png — side-by-side image / prediction / GT montage
  outputs/demo_metrics.json — per-phase Dice scores
"""

import argparse
import json
import os
import sys

# Windows/Anaconda guard, see run_ibsr_experiments.py for the full comment.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import MPADMMNet, dice_score
from data.datasets import SyntheticSegmentationDataset, load_ibsr_case


PHASE_CMAP = plt.get_cmap("tab10")


def colorise_label(lab_int: np.ndarray, n_phase: int):
    """lab_int: [H,W] integer labels 0..n_phase-1."""
    H, W = lab_int.shape
    out = np.zeros((H, W, 3))
    for i in range(n_phase):
        m = lab_int == i
        out[m] = np.array(PHASE_CMAP(i))[:3]
    return out


@torch.no_grad()
def run_synthetic_demo(model, n_samples=8, device=torch.device("cpu")):
    ds = SyntheticSegmentationDataset(n_samples=n_samples, H=128, W=128,
                                       n_phase=model.n_phase, seed=2024)
    images, preds, gts, dices = [], [], [], []
    for i in range(n_samples):
        s = ds[i]
        img = s["image"].unsqueeze(0).to(device)
        mask = s["mask"].unsqueeze(0).to(device)
        gt = s["label"].unsqueeze(0).to(device)
        seg, c, _ = model(img, mask=mask)
        images.append(img[0, 0].cpu().numpy())
        preds.append(seg[0].argmax(0).cpu().numpy())
        gts.append(gt[0].argmax(0).cpu().numpy())
        dices.append(dice_score(seg, gt, mask)[0].cpu().numpy() if False else
                     dice_score(seg, gt, mask).cpu().numpy())
    dices_arr = np.stack(dices)   # [B, N]
    return images, preds, gts, dices_arr


@torch.no_grad()
def run_ibsr_demo(model, root, n_cases=3, n_slices=5, device=torch.device("cpu")):
    import glob
    cases = sorted([p for p in glob.glob(os.path.join(root, "IBSR_*"))
                    if not os.path.basename(p).startswith("._") and os.path.isdir(p)])[:n_cases]
    images, preds, gts = [], [], []
    for case in cases:
        ana = os.path.join(case, os.path.basename(case) + "_ana_strip.nii.gz")
        seg_cands = [os.path.join(case, os.path.basename(case) + "_segTRI_ana.nii.gz"),
                     os.path.join(case, os.path.basename(case) + "_segTRI_ana.nii")]
        seg = next((p for p in seg_cands if os.path.exists(p)), None)
        samples = load_ibsr_case(ana, seg, num_slices=n_slices)
        for s in samples:
            img = s["image"].unsqueeze(0).to(device)
            mask = s["mask"].unsqueeze(0).to(device)
            seg_p, c, _ = model(img, mask=mask)
            images.append(img[0, 0].cpu().numpy())
            preds.append(seg_p[0].argmax(0).cpu().numpy())
            gts.append(s["label"].argmax(0).numpy() if s["label"].sum() > 0 else None)
    return images, preds, gts, None


def save_montage(images, preds, gts, out_path, n_phase, dices=None):
    n = len(images)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, ax = plt.subplots(rows * 3, cols, figsize=(3 * cols, 3 * rows * 3))
    if ax.ndim == 1:
        ax = ax[:, None]
    for i in range(n):
        r, c = i // cols, i % cols
        ax[3*r+0, c].imshow(images[i], cmap="gray"); ax[3*r+0,c].set_title("image"); ax[3*r+0,c].axis("off")
        ax[3*r+1, c].imshow(colorise_label(preds[i], n_phase)); ax[3*r+1,c].set_title("MPADMM-Net"); ax[3*r+1,c].axis("off")
        if gts[i] is not None:
            ax[3*r+2, c].imshow(colorise_label(gts[i], n_phase)); ax[3*r+2,c].set_title("GT"); ax[3*r+2,c].axis("off")
        else:
            ax[3*r+2,c].axis("off")
    # hide remaining axes
    for j in range(n, rows*cols):
        r, c = j // cols, j % cols
        for k in range(3):
            ax[3*r+k, c].axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, default="./outputs/mp_admm_net_best.pth")
    p.add_argument("--n-samples", type=int, default=8)
    p.add_argument("--ibsr-root", type=str, default=None)
    p.add_argument("--output-dir", type=str, default="./outputs")
    p.add_argument("--device", type=str, default="auto")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    ckpt_args = ckpt["args"]
    model = MPADMMNet(n_phase=ckpt_args["n_phase"], n_stages=ckpt_args["n_stages"],
                       share_params=ckpt_args.get("share_params", False)).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Loaded checkpoint from {args.checkpoint}; phases={ckpt_args['n_phase']}, stages={ckpt_args['n_stages']}")

    if args.ibsr_root is None:
        images, preds, gts, dices = run_synthetic_demo(model, args.n_samples, device)
    else:
        images, preds, gts, dices = run_ibsr_demo(model, args.ibsr_root, n_cases=2, n_slices=4, device=device)

    out = os.path.join(args.output_dir, "demo_grid.png")
    save_montage(images, preds, gts, out, model.n_phase, dices)
    print(f"Montage saved to {out}")

    if dices is not None:
        met = {"per_phase_dice_mean": dices.mean(0).tolist(),
               "mean_dice": float(dices.mean()),
               "n_samples": int(dices.shape[0])}
        with open(os.path.join(args.output_dir, "demo_metrics.json"), "w") as f:
            json.dump(met, f, indent=2)
        print("Per-phase Dice:", met["per_phase_dice_mean"], "mean:", met["mean_dice"])


if __name__ == "__main__":
    main()
