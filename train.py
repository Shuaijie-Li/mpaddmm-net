"""
MPADMM-Net training script on the synthetic multi-phase dataset.

Usage:
    python train.py --n-phase 4 --n-stages 8 --epochs 30 --batch-size 8
"""

import argparse
import os
import sys
import time
import json

# Windows/Anaconda guard, see run_ibsr_experiments.py for the full comment.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import MPADMMNet, DeeplySupervisedCELoss, dice_score
from data.datasets import SyntheticSegmentationDataset


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--n-phase", type=int, default=4)
    p.add_argument("--n-stages", type=int, default=8)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--image-size", type=int, default=128)
    p.add_argument("--train-size", type=int, default=400)
    p.add_argument("--val-size", type=int, default=80)
    p.add_argument("--share-params", action="store_true",
                   help="Tie parameters across stages (lightweight variant).")
    p.add_argument("--output-dir", type=str, default="./outputs")
    p.add_argument("--device", type=str, default="auto")
    return p.parse_args()


def auto_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train_one_epoch(model, loader, criterion, optim, device, epoch):
    model.train()
    tot, tot_dice = 0.0, np.zeros(model.n_phase)
    t0 = time.time()
    for it, batch in enumerate(loader):
        img = batch["image"].to(device)
        lab = batch["label"].to(device)
        mask = batch["mask"].to(device)
        optim.zero_grad()
        seg_prob, c, intermediates = model(img, mask=mask)
        loss, logs = criterion(seg_prob, intermediates, lab, mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optim.step()
        tot += loss.item()
        with torch.no_grad():
            d = dice_score(seg_prob, lab, mask).cpu().numpy()
        tot_dice += d
        if it % 20 == 0:
            print(f"  [epoch {epoch} it {it:3d}] loss={loss.item():.4f} "
                  f"CE_final={logs['ce_final'].item():.4f} "
                  f"CE_deep={logs['ce_deep'] if not isinstance(logs['ce_deep'],float) else 0:.4f} "
                  f"mean-dice={d.mean():.3f}")
    n = max(len(loader), 1)
    return tot / n, tot_dice / n, time.time() - t0


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    tot_loss, tot_dice = 0.0, np.zeros(model.n_phase)
    for batch in loader:
        img = batch["image"].to(device)
        lab = batch["label"].to(device)
        mask = batch["mask"].to(device)
        seg_prob, c, intermediates = model(img, mask=mask)
        loss, _ = criterion(seg_prob, intermediates, lab, mask)
        tot_loss += loss.item()
        tot_dice += dice_score(seg_prob, lab, mask).cpu().numpy()
    n = max(len(loader), 1)
    return tot_loss / n, tot_dice / n


def main():
    args = parse_args()
    device = torch.device(args.device) if args.device != "auto" else auto_device()
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Training MPADMM-Net (phases={args.n_phase}, stages={args.n_stages}, "
          f"share={args.share_params}) on {device}")

    # Dataset
    ds = SyntheticSegmentationDataset(
        n_samples=args.train_size + args.val_size,
        H=args.image_size, W=args.image_size, n_phase=args.n_phase, seed=42)
    train_ds, val_ds = random_split(
        ds, [args.train_size, args.val_size],
        generator=torch.Generator().manual_seed(0))
    train_ld = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_ld = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = MPADMMNet(
        n_phase=args.n_phase, n_stages=args.n_stages,
        share_params=args.share_params).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"#trainable parameters = {n_params:,}")

    criterion = DeeplySupervisedCELoss(intermediate_weight=0.3, tv_weight=0.0)
    optim = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.epochs)

    best_val_loss = float("inf")
    history = []
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_dice, tr_time = train_one_epoch(
            model, train_ld, criterion, optim, device, epoch)
        val_loss, val_dice = validate(model, val_ld, criterion, device)
        sched.step()
        per_phase = " ".join(f"{d:.3f}" for d in val_dice)
        print(f"Epoch {epoch:2d}/{args.epochs}  tr_loss={tr_loss:.4f} val_loss={val_loss:.4f} "
              f"mean-Dice(val)={val_dice.mean():.4f} per-phase=[{per_phase}] "
              f"time={tr_time:.1f}s")
        history.append({
            "epoch": epoch, "train_loss": tr_loss, "val_loss": val_loss,
            "train_dice": tr_dice.tolist(), "val_dice": val_dice.tolist(),
        })
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                "model_state": model.state_dict(),
                "args": vars(args),
                "best_val_loss": best_val_loss,
            }, os.path.join(args.output_dir, "mp_admm_net_best.pth"))
        torch.save({
            "model_state": model.state_dict(),
            "args": vars(args),
            "history": history,
        }, os.path.join(args.output_dir, "mp_admm_net_last.pth"))

    with open(os.path.join(args.output_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)

    # ---- print learned parameters for reporting ----
    print("\nLearned per-stage parameters (softplus inverse → raw; positive):")
    print(f"{'stage':<6}{'mu':>10}{'beta':>10}{'rho':>10}{'eta':>10}{'alpha_c':>10}")
    layers = model.layers if not args.share_params else [model.shared_layer]
    for k, layer in enumerate(layers):
        mu = torch.nn.functional.softplus(layer.mu).item() + 1e-3
        beta = torch.nn.functional.softplus(layer.beta).item() + 1e-4
        rho = torch.nn.functional.softplus(layer.rho).item() + 1e-3
        eta = torch.nn.functional.softplus(layer.eta).item() + 1e-3
        alpha = torch.sigmoid(layer.alpha_c).item()
        print(f"{k:<6d}{mu:>10.4f}{beta:>10.4f}{rho:>10.4f}{eta:>10.4f}{alpha:>10.4f}")
    print("Saved best checkpoint to", os.path.join(args.output_dir, "mp_admm_net_best.pth"))


if __name__ == "__main__":
    main()
