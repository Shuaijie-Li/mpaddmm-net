"""
Leave-one-subject-out experiments on IBSR for the MPADMM-Net paper.

Compared methods
    ADMM-K{k}     classical (untrained) ADMM with k iterations
    MPADMM-Net    the unrolled network (trained, k stages)
    U-Net         standard encoder-decoder CNN baseline (trained)

Protocol
    * leave-one-subject-out (18 folds): each subject is the test set once while
      the network is trained on the remaining subjects,
    * every slice of the test subject is scored, per-case means are formed
      first, and the reported mean +/- std is taken across subjects,
    * classes scored are CSF / GM / WM (class 0 is the brain-exterior
      background that the mask removes) with Dice, IoU, sensitivity,
      specificity, HD95 and ASSD plus parameter count and inference time,
    * two-sided paired t-tests compare MPADMM-Net against every other method
      on the per-case mean Dice.

Outputs (into --out)
    results_per_slice.csv, results_per_case.csv, results_summary.md,
    results_summary.tex, stats.json, predictions.png

Quick smoke test (fast, on a few subjects):
    python run_ibsr_experiments.py --root <IBSR> --out ./outputs/ibsr_smoke \
        --max-subjects 4 --epochs 3 --methods admm mpadmm --admm-K 4
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import sys
import time
from typing import Dict, List, Sequence

# Windows/Anaconda guard.  numpy and scipy (via MKL) and PyTorch each load
# their own OpenMP runtime (libiomp5md.dll); having both in one process makes
# the process print "OMP: Error #15 ... libiomp5md.dll already initialised" and
# abort at the very end of the run.  Setting this before numpy is imported is
# the standard, Intel-documented workaround.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.ibsr_loader import (IBSRSlicesDataset, list_subjects, leave_one_out,
                              parse_label_map, PHASE_NAMES, find_subject_dir,
                              plan_subject_slices, cached_slice_bytes,
                              N_PHASE_IBSR)
import metrics as M
from admm_baseline import admm_segment
from memguard import (apply_memory_guard, report_memory, peak_rss_mib,
                      rss_mib, available_mib)

CLASS_NAMES = ["background", "CSF", "GM", "WM"]
SCORED = (1, 2, 3)
# How many prediction maps per subject/method are kept in RAM for the figure.
# Keeping every slice of every subject used to cost ~3 GiB on the 18-subject
# run; four slices are plenty for predictions.png.
FIG_KEEP = 4


# --------------------------------------------------------------------------- #
#  Argument parsing
# --------------------------------------------------------------------------- #
DEFAULT_IBSR_ROOT = os.environ.get("IBSR_ROOT", "./data/IBSR_nifti_stripped")


def parse_args():
    p = argparse.ArgumentParser(description="IBSR leave-one-out experiments.")
    p.add_argument("--root", type=str, default=DEFAULT_IBSR_ROOT,
                   help="IBSR root directory "
                        "(default: the IBSR_ROOT env var, else "
                        "./data/IBSR_nifti_stripped)")
    p.add_argument("--out", type=str, default="./outputs/ibsr_loso")
    p.add_argument("--methods", nargs="+", default=["admm", "mpadmm", "unet"],
                   choices=["admm", "mpadmm", "unet", "pottsmgnet"])
    p.add_argument("--max-subjects", type=int, default=0,
                   help="0 = all subjects (use a small value for a smoke test)")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=4,
                   help="training mini-batch (slices) per fold.  The unrolled "
                        "net's activation memory grows linearly with this, so 4 "
                        "is the safe default on a laptop; the training memory "
                        "guard may lower it further (default 4)")
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--n-stages", type=int, default=8, help="ADMM stages of MPADMM-Net")
    p.add_argument("--admm-K", type=int, nargs="+", default=[2, 4, 8, 16],
                   help="iteration counts for the classical ADMM baseline")
    p.add_argument("--admm-mu", type=float, default=5.0)
    p.add_argument("--admm-beta", type=float, default=0.005)
    p.add_argument("--admm-rho", type=float, default=2.0)
    p.add_argument("--admm-eta", type=float, default=5.0)
    p.add_argument("--slice-axis", type=int, default=-1,
                   help="through-plane axis; -1 auto-detects from spacing "
                        "(default)")
    p.add_argument("--max-slices-per-subject", type=int, default=0,
                   help="0 = keep every surviving slice; a positive value keeps "
                        "that many evenly spaced slices per subject, which cuts "
                        "RAM and CPU time but makes the protocol refer to a "
                        "subsampled slab")
    p.add_argument("--min-brain-voxels", type=int, default=300)
    p.add_argument("--min-brain-fraction", type=float, default=0.15)
    p.add_argument("--mem-guard", type=str, default="auto",
                   choices=["auto", "warn", "strict", "off"],
                   help="pre-flight RAM check driven by the NIfTI headers "
                        "(default auto): 'auto' lowers the slice count until the "
                        "cache fits the free memory, 'warn' only prints, "
                        "'strict' aborts, 'off' skips the check")
    p.add_argument("--ram-headroom-mib", type=float, default=900.0,
                   help="memory kept free for torch/matplotlib when the guard "
                        "sizes the slice cache (default 900 MiB)")
    p.add_argument("--label-map", type=str, default="",
                   help="manual code:phase map such as '3:1,2:2,1:3' "
                        "(0 bg, 1 CSF, 2 GM, 3 WM); empty = infer from "
                        "the mean T1 intensity of every code")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--patience", type=int, default=0,
                   help="0 = train the full number of epochs")
    p.add_argument("--no-checkpoint", action="store_true",
                   help="disable gradient checkpointing in MPADMM-Net.  Each "
                        "unrolled stage is then kept for the backward pass, "
                        "which costs O(n_stages) activations and is exactly what "
                        "exhausted RAM before; only use it if memory is ample")
    p.add_argument("--train-crop", type=int, default=0,
                   help="centre-crop each training slice to this many pixels "
                        "before it enters the network (0 = no crop).  Inference "
                        "still scores the full slice.  Use 192 or 160 on a "
                        "memory-tight machine")
    p.add_argument("--train-mem-guard", type=str, default="auto",
                   choices=["auto", "off"],
                   help="before training, measure the real footprint of one "
                        "full-size training step and lower --batch-size until it "
                        "fits the free memory (default auto)")
    # ------------------------------------------------------------------ #
    #  Fair-comparison switches (added for the revision experiments)
    # ------------------------------------------------------------------ #
    p.add_argument("--mask-mode", type=str, default="brain",
                   choices=["brain", "full"],
                   help="'brain' (default): the ground-truth brain mask is used "
                        "as a prior by every trained model and at scoring time. "
                        "'full': the mask is all ones, i.e. no spatial prior "
                        "anywhere -- use this for the prior-free setting")
    p.add_argument("--mpadmm-variant", type=str, default="full",
                   choices=["full", "scalar"],
                   help="'full' = 5,648-parameter expanded network; "
                        "'scalar' = the 60-parameter scalar-only ablation model")
    p.add_argument("--unet-mask-input", action="store_true",
                   help="feed the mask as a second input channel to U-Net, so "
                        "both trained models see exactly the same information")
    p.add_argument("--full-fov-loss", action="store_true",
                   help="compute the cross-entropy over the whole field of view "
                        "instead of the brain mask only (background included). "
                        "Removes the unfair advantage MPADMM-Net gets from its "
                        "hard mask constraint")
    p.add_argument("--resume", action="store_true",
                   help="skip the folds that a previous (interrupted) run in the "
                        "same --out directory already finished; per-fold rows are "
                        "checkpointed to _partial_<method>.json after every fold")
    p.add_argument("--dump-preds", type=str, default="",
                   help="directory where every test-slice prediction is saved as "
                        "pred_<subject>.npz (preds uint8 [n,H,W] + slice_index). "
                        "Use it to redraw the qualitative figures without "
                        "retraining")
    return p.parse_args()


def auto_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------- #
#  Models
# --------------------------------------------------------------------------- #
def build_model(kind: str, n_phase: int, n_stages: int, device: torch.device,
                use_checkpoint: bool = True, variant: str = "full",
                unet_mask_input: bool = False):
    if kind == "mpadmm":
        if variant == "scalar":
            from models import MPADMMNetScalar
            return MPADMMNetScalar(n_phase=n_phase, n_stages=n_stages,
                                   use_checkpoint=use_checkpoint).to(device)
        from models import MPADMMNet
        return MPADMMNet(n_phase=n_phase, n_stages=n_stages,
                         use_checkpoint=use_checkpoint).to(device)
    if kind == "unet":
        from models.unet import UNet
        in_ch = 2 if unet_mask_input else 1        # image (+ brain mask)
        return UNet(in_ch=in_ch, n_class=n_phase, base=16, depth=4).to(device)
    if kind == "pottsmgnet":
        from models.potts_mgnet import PottsMGNet
        return PottsMGNet(n_phase=n_phase, n_stages=n_stages).to(device)
    raise ValueError(kind)


def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def masked_ce(prob, label, mask, eps: float = 1e-8):
    """Cross-entropy over the brain mask only."""
    logp = torch.log(prob.clamp_min(eps))
    ce = -(label * logp).sum(1)
    if mask is not None:
        ce = ce * mask[:, 0]
        return ce.sum() / mask[:, 0].sum().clamp_min(1.0)
    return ce.mean()


def forward_loss(kind: str, model, img, label, mask, criterion=None,
                 unet_mask_input: bool = False, full_fov: bool = False):
    """Return ``(loss, seg_prob)`` with ``seg_prob`` a probability map [B,N,H,W].

    ``full_fov`` selects the supervision footprint: ``False`` keeps the original
    brain-mask-only cross-entropy, ``True`` supervises every pixel including the
    exterior background.  The model *input* is unchanged either way -- MPADMM-Net
    still receives the mask for its hard constraint, so the comparison stays
    architecture-for-architecture.
    """
    loss_mask = None if full_fov else mask
    if kind == "mpadmm":
        seg_prob, _, inter, ds_w = model(img, mask=mask)
        loss, _ = criterion(seg_prob, inter, label, loss_mask, ds_w=ds_w)
        return loss, seg_prob
    if kind == "pottsmgnet":
        seg_prob = model(img, mask=mask)
        return masked_ce(seg_prob, label, loss_mask), seg_prob
    # U-Net: cross-entropy on the softmax output (optionally mask as 2nd channel)
    x = torch.cat([img, mask], dim=1) if unet_mask_input else img
    prob = torch.softmax(model(x), dim=1)
    return masked_ce(prob, label, loss_mask), prob


# --------------------------------------------------------------------------- #
#  Training
# --------------------------------------------------------------------------- #
def build_criterion(kind: str):
    """Loss used to train ``kind``; shared by training and the memory probe."""
    if kind == "mpadmm":
        from models import DeeplySupervisedCELoss
        return DeeplySupervisedCELoss(intermediate_weight=0.3, tv_weight=0.0)
    return None


def guard_train_memory(kind, model, slices, args, device, criterion,
                       log_prefix=""):
    """Measure the real training footprint and cap ``--batch-size`` to RAM.

    The pre-flight guard in ``memguard`` sizes the *slice cache* only -- it
    cannot see torch, and torch's activation memory is what actually ran out
    here (``DefaultCPUAllocator: not enough memory`` while the cache sat at
    135 MiB).  This guard runs one full-size forward+backward on a single slice,
    reads the resulting RSS increase, and derives the largest batch that still
    fits the free memory.  With gradient checkpointing on, the footprint grows
    linearly in the batch size, so the estimate is a fair one.

    Returns a dict that is recorded in ``stats.json``.
    """
    info = {"probe_delta_mib": None,
            "batch_size_requested": int(args.batch_size),
            "batch_size_used": int(args.batch_size),
            "checkpoint": not args.no_checkpoint,
            "train_crop": int(args.train_crop)}
    if args.train_mem_guard == "off" or not slices:
        return info

    sample = slices[0]
    img = sample["image"][None].to(device).float()
    lab = sample["label"][None].to(device).float()
    msk = sample["mask"][None].to(device).float()
    before = rss_mib()
    delta = None
    try:
        model.zero_grad(set_to_none=True)
        loss, _ = forward_loss(kind, model, img, lab, msk, criterion,
                               unet_mask_input=getattr(args, "unet_mask_input", False),
                               full_fov=getattr(args, "full_fov_loss", False))
        loss.backward()
        after = rss_mib()
        if before is not None and after is not None:
            delta = max(after - before, 0.0)
    except RuntimeError as exc:            # the probe itself ran out of memory
        print(f"  [train-mem] probe could not complete: {exc}")
        delta = None
    finally:
        model.zero_grad(set_to_none=True)
        if "img" in locals():
            del img, lab, msk
        gc.collect()

    if delta is None:
        return info
    info["probe_delta_mib"] = round(delta, 1)

    avail = available_mib()
    if avail is None:
        print(f"  [train-mem] one full-size training step costs ~{delta:.0f} MiB "
              f"RSS (install psutil to let the guard size the batch)")
        return info
    budget = max(256.0, avail - float(args.ram_headroom_mib))
    safe = max(1, int(budget // max(delta, 1.0)))
    print(f"  [train-mem] one full-size training step costs ~{delta:.0f} MiB "
          f"RSS; free {avail:.0f} MiB - {args.ram_headroom_mib:.0f} MiB headroom "
          f"= {budget:.0f} MiB budget -> up to {safe} slice(s) per batch")
    if safe < args.batch_size:
        print(f"  [train-mem] lowering --batch-size {args.batch_size} -> {safe} "
              f"to fit RAM.  On a machine with more free memory raise it back "
              f"with --batch-size, or cut the peak with --train-crop 192")
        args.batch_size = safe
        info["batch_size_used"] = safe
        info["downgraded"] = True
    return info


def train_model(kind, model, slices, args, device, log_prefix=""):
    loader = DataLoader(slices, batch_size=args.batch_size, shuffle=True,
                        num_workers=0)
    criterion = build_criterion(kind)

    crop = int(getattr(args, "train_crop", 0) or 0)
    optim = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=max(args.epochs, 1))
    best = float("inf")
    best_state = None
    for ep in range(1, args.epochs + 1):
        model.train()
        tot = 0.0
        for batch in loader:
            img = batch["image"].to(device)
            # label is uint8 one-hot and mask is bool: cast to float so the
            # losses / models keep working on the same dtype as before.
            lab = batch["label"].to(device, dtype=torch.float32)
            msk = batch["mask"].to(device, dtype=torch.float32)
            if 0 < crop < img.shape[-1]:     # optional centre crop (RAM relief)
                h0 = (img.shape[-2] - crop) // 2
                w0 = (img.shape[-1] - crop) // 2
                img = img[..., h0:h0 + crop, w0:w0 + crop]
                lab = lab[..., h0:h0 + crop, w0:w0 + crop]
                msk = msk[..., h0:h0 + crop, w0:w0 + crop]
            optim.zero_grad()
            loss, _ = forward_loss(kind, model, img, lab, msk, criterion,
                               unet_mask_input=getattr(args, "unet_mask_input", False),
                               full_fov=getattr(args, "full_fov_loss", False))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optim.step()
            tot += float(loss.item())
            del img, lab, msk, loss, _     # drop the graph before the next step
        sched.step()
        avg = tot / max(len(loader), 1)
        if avg < best:
            best = avg
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if args.epochs <= 5 or ep % 5 == 0 or ep == args.epochs:
            used = rss_mib()
            peak = peak_rss_mib()
            mem = ""
            if used:
                mem = f"   RSS {used:.0f} MiB"
                if peak:
                    mem += f" peak {peak:.0f}"
            print(f"    {log_prefix}epoch {ep:3d}/{args.epochs}  loss={avg:.4f}{mem}")
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


@torch.no_grad()
def predict(kind, model, sample, device, unet_mask_input: bool = False) -> np.ndarray:
    img = sample["image"][None].to(device)
    msk = sample["mask"][None].to(device, dtype=torch.float32)
    if kind == "mpadmm":
        out, _, _, _ = model(img, mask=msk)
    elif kind == "pottsmgnet":
        out = model(img, mask=msk)
    else:
        x = torch.cat([img, msk], dim=1) if unet_mask_input else img
        out = torch.softmax(model(x), dim=1)
    return out.argmax(1)[0].cpu().numpy()


# --------------------------------------------------------------------------- #
#  Classical ADMM baseline
# --------------------------------------------------------------------------- #
def remap_by_means(pred: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Reorder ADMM phases so that they follow increasing region mean.

    The classical solver numbers its phases arbitrarily; sorting by the learned
    region means maps them onto (background, CSF, GM, WM).
    """
    order = np.argsort(c)
    remap = np.empty_like(order)
    for rank, phase in enumerate(order):
        remap[phase] = rank
    return remap[pred]


def run_admm_baseline(ds, grouped, args, K):
    ps = ds.metas[ds.subject_ids[0]]["plane_spacing"]
    case_rows = []
    for sid in ds.subject_ids:
        rows = []
        for s in grouped[sid]:
            f = np.asarray(s["image"])[0].astype(np.float64)
            mask = np.asarray(s["mask"])[0] > 0.5
            _, v, c = admm_segment(f, n_phase=4, K=K, mu=args.admm_mu,
                                   beta=args.admm_beta, rho=args.admm_rho,
                                   eta=args.admm_eta)
            pred = remap_by_means(v.argmax(0), c)
            rows.append(M.evaluate_slice(
                pred, np.asarray(s["label"]), classes=SCORED,
                names=CLASS_NAMES, spacing=ps, mask=mask))
        case_rows.append(M.aggregate(rows))
    return case_rows


# --------------------------------------------------------------------------- #
#  Reporting
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
#  Per-fold checkpointing (so an interrupted 18-fold run can be resumed)
# --------------------------------------------------------------------------- #
def partial_file(out_dir: str, tag: str) -> str:
    return os.path.join(out_dir, "_partial_" + tag.replace(" ", "_") + ".json")


def save_partial(out_dir: str, tag: str, payload: dict):
    path = partial_file(out_dir, tag)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f)
    os.replace(tmp, path)      # atomic: a crash never leaves a half file


def load_partial(out_dir: str, tag: str):
    path = partial_file(out_dir, tag)
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except Exception as exc:
        print(f"[warn] could not read {path}: {exc}")
        return None


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def summary_line(tag, case_rows, keys):
    cells = []
    for k in keys:
        vals = np.array([c[k][0] for c in case_rows if k in c], dtype=float)
        vals = vals[np.isfinite(vals)]
        cells.append(f"{vals.mean():.3f}$\\pm${vals.std(ddof=1):.3f}"
                     if vals.size > 1 else f"{vals.mean():.3f}")
    return tag, cells


def make_tables(results, keys):
    lines = []
    header = ["Method"] + [k.replace("dice_", "Dice ").replace("iou_", "IoU ")
                           .replace("sen_", "Sen ").replace("spe_", "Spe ")
                           .replace("hd95_", "HD95 ").replace("assd_", "ASSD ")
                           for k in keys]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "---|" * len(header))
    for tag, case_rows in results.items():
        _, cells = summary_line(tag, case_rows, keys)
        lines.append("| " + " | ".join([tag] + cells) + " |")

    tex = [r"\begin{tabular}{l" + "c" * len(keys) + "}", r"\hline",
           " & ".join(header) + r" \\", r"\hline"]
    for tag, case_rows in results.items():
        _, cells = summary_line(tag, case_rows, keys)
        tex.append(tag + " & " + " & ".join(cells) + r" \\")
    tex += [r"\hline", r"\end{tabular}"]
    return "\n".join(lines), "\n".join(tex)


def paired_stats(results, keys):
    out = {}
    if "MPADMM-Net" not in results:
        return out
    ref = {k: np.array([c[k][0] for c in results["MPADMM-Net"]], dtype=float)
           for k in keys}
    for tag, case_rows in results.items():
        if tag == "MPADMM-Net":
            continue
        entry = {}
        for k in keys:
            other = np.array([c[k][0] for c in case_rows], dtype=float)
            n = min(len(ref[k]), len(other))
            t, p = M.paired_ttest(ref[k][:n], other[:n])
            w, pw = M.wilcoxon_test(ref[k][:n], other[:n])
            entry[k] = {"t": t, "p_ttest": p, "W": w, "p_wilcoxon": pw}
        out[tag] = entry
    return out


def make_prediction_figure(ds, grouped, results_preds, out_path, n_show=3):
    """results_preds: {subject: {method: list_of_labelmaps}} from the last fold."""
    if not results_preds:
        return
    sid = list(results_preds.keys())[0]
    methods = list(results_preds[sid].keys())
    slices = grouped[sid]
    n_col = 1 + len(methods)
    rows = min(n_show, len(slices))
    fig, axes = plt.subplots(rows, n_col, figsize=(2.6 * n_col, 2.6 * rows))
    axes = np.atleast_2d(axes)
    cmap = plt.get_cmap("viridis")
    for r in range(rows):
        s = slices[r * max(len(slices) // rows, 1)]
        gt = np.asarray(s["label"]).argmax(0)
        axes[r, 0].imshow(np.asarray(s["image"])[0], cmap="gray")
        axes[r, 0].set_title("input" if r == 0 else "", fontsize=9)
        for c, (m, maps) in enumerate(results_preds[sid].items(), start=1):
            if r >= len(maps):
                continue
            axes[r, c].imshow(maps[r * max(len(maps) // rows, 1)],
                              cmap=cmap, vmin=0, vmax=3, interpolation="nearest")
            if r == 0:
                axes[r, c].set_title(m, fontsize=9)
        for c in range(n_col):
            axes[r, c].axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
#  Main
# --------------------------------------------------------------------------- #
def main():
    args = parse_args()
    if not os.path.isdir(args.root):
        sys.exit("[ERROR] IBSR root not found: " + str(args.root) + "\n"
                 "        请把 --root 指向包含 IBSR_01, IBSR_02 ... 子文件夹的那一层目录")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = auto_device() if args.device == "auto" else torch.device(args.device)
    os.makedirs(args.out, exist_ok=True)
    print(f"device = {device}")

    ids = [s for s, _ in list_subjects(args.root)]
    if args.max_subjects:
        ids = ids[:args.max_subjects]
    print(f"subjects: {ids}")

    # ---- pre-flight RAM guard: decide the slice budget BEFORE allocating ----
    mem_info = apply_memory_guard(args, ids, N_PHASE_IBSR)
    if mem_info.get("slices_per_subject"):
        args.max_slices_per_subject = int(mem_info["slices_per_subject"])

    label_map = parse_label_map(getattr(args, "label_map", ""))
    if label_map:
        print(f"using manual label map: {label_map}")
    ds = IBSRSlicesDataset(args.root, subject_ids=ids, slice_axis=args.slice_axis,
                           min_brain_voxels=args.min_brain_voxels,
                           min_brain_fraction=args.min_brain_fraction,
                           label_map=label_map,
                           max_slices_per_subject=args.max_slices_per_subject,
                           mask_mode=args.mask_mode)
    grouped = ds.subjects_with_slices()
    print(f"total slices: {len(ds)}   per subject: "
          f"{ {s: len(grouped[s]) for s in ds.subject_ids} }")
    report_memory(ds, note="(after loading)")

    keys = [f"dice_{n}" for n in CLASS_NAMES[1:]] + \
           [f"iou_{n}" for n in CLASS_NAMES[1:]] + \
           [f"sen_{n}" for n in CLASS_NAMES[1:]] + \
           [f"spe_{n}" for n in CLASS_NAMES[1:]] + \
           [f"hd95_{n}" for n in CLASS_NAMES[1:]] + \
           [f"assd_{n}" for n in CLASS_NAMES[1:]]

    results: Dict[str, List[Dict[str, tuple]]] = {}
    per_slice_rows = []
    extras = {}
    train_mem_by_method: Dict[str, dict] = {}
    preds_for_fig: Dict[str, Dict[str, List[np.ndarray]]] = {}

    # ---------------- classical ADMM ----------------
    if "admm" in args.methods:
        for K in args.admm_K:
            t0 = time.time()
            tag = f"ADMM-K{K}"
            print(f"[{tag}] running ...")
            results[tag] = run_admm_baseline(ds, grouped, args, K)
            extras[tag] = {"params": 0, "time_per_slice": (time.time() - t0) / max(len(ds), 1)}
            gc.collect()
            report_memory(ds, note=f"after {tag} ({(time.time() - t0) / 60:.1f} min)")

    # ---------------- trained networks, LOOCV ----------------
    for kind, tag in (("mpadmm", "MPADMM-Net"), ("unet", "U-Net"),
                      ("pottsmgnet", "PottsMGNet")):
        if kind not in args.methods:
            continue
        if kind == "mpadmm" and getattr(args, "mpadmm_variant", "full") == "scalar":
            tag = "MPADMM-Scalar"     # keeps the ablation CSV self-describing
        print(f"[{tag}] leave-one-out training ...")
        case_rows = []
        t_train = 0.0
        t_infer = 0.0
        n_infer = 0
        n_out_bad = 0          # voxels outside the brain mask labelled as tissue
        n_out_tot = 0          # voxels outside the brain mask (diagnostic only)
        done_ids: List[str] = []
        done_rows: List[dict] = []
        saved_params = 0
        if getattr(args, "resume", False):
            prev = load_partial(args.out, tag)
            if prev is not None:
                done_ids = list(prev.get("test_ids", []))
                done_rows = list(prev.get("case_rows", []))
                t_train = float(prev.get("t_train", 0.0))
                t_infer = float(prev.get("t_infer", 0.0))
                n_infer = int(prev.get("n_infer", 0))
                n_out_bad = int(prev.get("n_out_bad", 0))
                n_out_tot = int(prev.get("n_out_tot", 0))
                saved_params = int(prev.get("params", 0))
                print(f"[resume] {tag}: {len(done_ids)} fold(s) already finished "
                      f"({done_ids}), skipping them")
        model = None
        train_mem = None
        for fold, (train_ids, test_ids) in enumerate(leave_one_out(ds.subject_ids), 1):
            if test_ids[0] in done_ids:      # finished in an earlier session
                print(f"  fold {fold}/{len(ds.subject_ids)}  test={test_ids}  "
                      f"[resume] already computed, reusing its rows")
                case_rows.append(done_rows[done_ids.index(test_ids[0])])
                continue
            train_slices = [s for sid in train_ids for s in grouped[sid]]
            model = build_model(kind, len(CLASS_NAMES), args.n_stages, device,
                                use_checkpoint=not args.no_checkpoint,
                                variant=getattr(args, "mpadmm_variant", "full"),
                                unet_mask_input=getattr(args, "unet_mask_input", False))
            print(f"  fold {fold}/{len(ds.subject_ids)}  "
                  f"train={len(train_slices)} slices  test={test_ids}")
            if fold == 1:
                # measure the real torch footprint once, before the heavy run
                train_mem = guard_train_memory(kind, model, train_slices, args,
                                               device, build_criterion(kind),
                                               log_prefix=f"fold{fold} ")
            t0 = time.time()
            model = train_model(kind, model, train_slices, args, device,
                                log_prefix=f"fold{fold} ")
            t_train += time.time() - t0
            ps = ds.metas[test_ids[0]]["plane_spacing"]
            dump_dir = getattr(args, "dump_preds", "") or ""
            for sid in test_ids:
                rows = []
                maps = []
                dumps = []
                dumps_z = []
                slices_t = grouped[sid]
                keep = set(np.unique(np.linspace(
                    0, len(slices_t) - 1, min(FIG_KEEP, len(slices_t))
                ).round().astype(int)).tolist())
                for j, s in enumerate(slices_t):
                    t1 = time.time()
                    pred = predict(kind, model, s, device,
                                   unet_mask_input=getattr(args, "unet_mask_input", False))
                    t_infer += time.time() - t1
                    n_infer += 1
                    # diagnostic: how much tissue is painted outside the brain
                    # mask.  A model trained with mask-only supervision can put
                    # arbitrary labels there; the score never sees it.
                    m_out = np.asarray(s["mask"])[0] > 0.5
                    n_out_bad += int(((pred != 0) & (~m_out)).sum())
                    n_out_tot += int((~m_out).sum())
                    if j in keep:          # a few maps for predictions.png only
                        maps.append(pred)
                    if dump_dir:
                        dumps.append(pred.astype(np.uint8))
                        dumps_z.append(int(s.get("slice_index", j)))
                    rows.append(M.evaluate_slice(
                        pred, np.asarray(s["label"]), classes=SCORED,
                        names=CLASS_NAMES, spacing=ps,
                        mask=np.asarray(s["mask"])[0] > 0.5))
                case_rows.append(M.aggregate(rows))
                preds_for_fig.setdefault(sid, {})[tag] = maps
                if dump_dir:
                    os.makedirs(dump_dir, exist_ok=True)
                    np.savez_compressed(
                        os.path.join(dump_dir, f"pred_{tag.replace(' ', '_')}_{sid}.npz"),
                        preds=np.stack(dumps).astype(np.uint8),
                        slice_index=np.asarray(dumps_z, dtype=np.int32))
            # checkpoint this fold so a crash / reboot costs at most one fold
            done_ids.append(test_ids[0])
            done_rows.append(case_rows[-1])
            save_partial(args.out, tag, {
                "test_ids": done_ids, "case_rows": done_rows,
                "t_train": t_train, "t_infer": t_infer, "n_infer": n_infer,
                "n_out_bad": n_out_bad, "n_out_tot": n_out_tot,
                "params": count_params(model) if model else saved_params})
        results[tag] = case_rows
        extras[tag] = {"params": count_params(model) if model else saved_params,
                       "time_per_slice": t_infer / max(n_infer, 1),
                       "train_seconds": t_train,
                       "outside_fg_rate": (n_out_bad / n_out_tot
                                            if n_out_tot else None)}
        if train_mem is not None:
            train_mem_by_method[tag] = train_mem
        del model
        gc.collect()
        report_memory(ds, note=f"after {tag}")

    # ---------------- outputs ----------------
    with open(os.path.join(args.out, "results_summary.md"), "w") as f:
        md, tex = make_tables(results, keys)
        f.write("# IBSR leave-one-subject-out results (mean $\\pm$ std over subjects)\n\n")
        f.write(md + "\n")
    with open(os.path.join(args.out, "results_summary.tex"), "w") as f:
        f.write(tex + "\n")

    stats = paired_stats(results, keys)
    with open(os.path.join(args.out, "stats.json"), "w") as f:
        json.dump({"extras": extras, "paired_vs_mpadmm": stats,
                   "memory": mem_info,
                   "train_memory": train_mem_by_method,
                   "protocol": {
                       "subjects": len(ds.subject_ids),
                       "subject_ids": list(ds.subject_ids),
                       "slices_per_subject_cap": int(args.max_slices_per_subject),
                       "slices_scored": len(ds),
                       "slice_axis": int(args.slice_axis),
                       "epochs": int(args.epochs),
                       "batch_size": int(args.batch_size),
                       "n_stages": int(args.n_stages),
                       "checkpoint": not args.no_checkpoint,
                       "train_crop": int(args.train_crop),
                       "admm_K": list(args.admm_K),
                       "mask_mode": args.mask_mode,
                       "mpadmm_variant": args.mpadmm_variant,
                       "unet_mask_input": bool(args.unet_mask_input),
                       "full_fov_loss": bool(args.full_fov_loss),
                       "methods": list(args.methods)}},
                  f, indent=2)
    print(f"[RAM] peak RSS for the whole run: "
          f"{peak_rss_mib() or float('nan'):.0f} MiB")

    # per-case csv
    header = ["method", "subject"] + keys
    rows = []
    for tag, case_rows in results.items():
        for sid, c in zip(ds.subject_ids, case_rows):
            rows.append([tag, sid] + [round(c[k][0], 5) for k in keys])
    write_csv(os.path.join(args.out, "results_per_case.csv"), header, rows)

    try:
        make_prediction_figure(ds, grouped, preds_for_fig,
                               os.path.join(args.out, "predictions.png"))
    except Exception as exc:  # never lose the numeric results over a plot
        print(f"[warn] could not render predictions.png: {exc}")

    # console summary
    print("\n================ SUMMARY (mean Dice) ================")
    for tag, case_rows in results.items():
        dm = np.array([[c[f"dice_{n}"][0] for n in CLASS_NAMES[1:]]
                       for c in case_rows], dtype=float)
        overall = dm.mean()
        print(f"{tag:<14} CSF={dm[:,0].mean():.3f}  GM={dm[:,1].mean():.3f}  "
              f"WM={dm[:,2].mean():.3f}  mean={overall:.3f}   "
              f"params={extras.get(tag,{}).get('params','-')}   "
              f"outside-FG={extras.get(tag,{}).get('outside_fg_rate', float('nan')):.4f}")
    print(f"\nwrote results to {args.out}")


if __name__ == "__main__":
    main()
