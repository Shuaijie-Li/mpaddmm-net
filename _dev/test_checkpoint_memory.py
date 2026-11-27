"""
Regression gate for the gradient-checkpointing fix in ``models/mp_admm_net.py``.

Two things must hold, and both are checked here:

1. **Correctness** -- running a stage under ``torch.utils.checkpoint`` must give
   the *same* loss and the *same* gradients as the plain forward/backward.  A
   checkpointed model that silently reports different gradients would invalidate
   every number in the paper, so this is a hard gate.
2. **Memory** -- the checkpointed run must peak at clearly less resident memory
   than the plain one at the same batch size, which is the whole point of the
   fix.  Peak RSS is monotone, so the two configurations are measured in two
   separate child processes.

Run it after touching ``mp_admm_net.py``:

    python _dev/test_checkpoint_memory.py             # gradient + memory
    python _dev/test_checkpoint_memory.py --grad-only  # gradient only (fast)
    python _dev/test_checkpoint_memory.py --B 8 --H 256 --W 256   # big config

Exit code is 0 only when every check passes.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

import torch                                             # noqa: E402

from models import MPADMMNet                            # noqa: E402
from models.losses import DeeplySupervisedCELoss        # noqa: E402

SELF = os.path.abspath(__file__)
N_PHASE = 4
N_STAGES = 8


# --------------------------------------------------------------------------- #
def _peak_mib() -> float:
    """Peak resident set size (VmHWM) of this process, in MiB."""
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return float(line.split()[1]) / 1024.0
    except Exception:
        pass
    return float("nan")


def make_inputs(B, H, W, N, seed=0):
    """Deterministic toy batch: greyscale image in [0,1] and band labels."""
    g = torch.Generator().manual_seed(seed)
    f = torch.rand(B, 1, H, W, generator=g)
    idx = (f[:, 0] * N).clamp(0, N - 1).long()
    lab = torch.zeros(B, N, H, W)
    lab.scatter_(1, idx[:, None], 1.0)
    msk = torch.ones(B, 1, H, W)
    return f, lab, msk


def build(use_checkpoint: bool):
    # MPADMMNet's parameters are deterministic (linspace + identity refine),
    # so the two runs start from bit-identical weights without seeding.
    model = MPADMMNet(n_phase=N_PHASE, n_stages=N_STAGES,
                      use_checkpoint=use_checkpoint)
    crit = DeeplySupervisedCELoss(intermediate_weight=0.3, tv_weight=0.0)
    return model, crit


def grads_of(use_checkpoint, f, lab, msk):
    model, crit = build(use_checkpoint)
    model.zero_grad(set_to_none=True)
    seg, _c, inter = model(f, mask=msk)
    loss, _ = crit(seg, inter, lab, msk)
    loss.backward()
    grads = {k: (None if p.grad is None else p.grad.detach().clone())
             for k, p in model.named_parameters()}
    return float(loss.detach()), seg.detach().clone(), grads


# --------------------------------------------------------------------------- #
def test_gradient_equivalence(f, lab, msk) -> bool:
    l_plain, seg_plain, g_plain = grads_of(False, f, lab, msk)
    l_ckpt, seg_ckpt, g_ckpt = grads_of(True, f, lab, msk)

    ok = True
    if abs(l_plain - l_ckpt) > 1e-5:
        print(f"  FAIL loss differs: plain={l_plain:.8f} ckpt={l_ckpt:.8f}")
        ok = False
    else:
        print(f"  ok   loss matches: {l_plain:.8f}")

    if not torch.allclose(seg_plain, seg_ckpt, atol=1e-6, rtol=1e-5):
        d = (seg_plain - seg_ckpt).abs().max().item()
        print(f"  FAIL output differs, max|d|={d:.3e}")
        ok = False
    else:
        print(f"  ok   output matches (N={N_PHASE}, {tuple(seg_plain.shape)})")

    worst = 0.0
    n_bad = 0
    for k in g_plain:
        a, b = g_plain[k], g_ckpt[k]
        if (a is None) != (b is None):
            print(f"  FAIL grad presence differs for {k}")
            n_bad += 1
            ok = False
            continue
        if a is None:
            continue
        d = (a - b).abs().max().item()
        worst = max(worst, d)
        if not torch.allclose(a, b, atol=1e-6, rtol=1e-5):
            print(f"  FAIL grad differs for {k}, max|d|={d:.3e}")
            n_bad += 1
            ok = False
    n_grad = sum(1 for v in g_plain.values() if v is not None)
    if n_bad == 0:
        print(f"  ok   {n_grad} parameter gradients match (worst |d|={worst:.3e})")
    return ok


def measure_memory_child(args) -> None:
    """Child mode: run one forward+backward and print the peak RSS."""
    f, lab, msk = make_inputs(args.B, args.H, args.W, N_PHASE)
    model, crit = build(args.checkpoint == "on")
    seg, _c, inter = model(f, mask=msk)
    loss, _ = crit(seg, inter, lab, msk)
    loss.backward()
    print(f"PEAK_MIB {_peak_mib():.1f}")


def peak_via_subprocess(checkpoint: bool, B, H, W):
    cmd = [sys.executable, SELF, "--mode", "mem",
           "--checkpoint", "on" if checkpoint else "off",
           "--B", str(B), "--H", str(H), "--W", str(W)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    for line in res.stdout.splitlines():
        if line.startswith("PEAK_MIB"):
            return float(line.split()[1])
    print("  child failed:\n" + res.stdout + res.stderr)
    return None


def test_memory(B, H, W) -> bool:
    print(f"  measuring batch {B} on {H}x{W} in two child processes ...")
    plain = peak_via_subprocess(False, B, H, W)
    ckpt = peak_via_subprocess(True, B, H, W)
    if plain is None or ckpt is None:
        print("  FAIL could not measure the peak RSS")
        return False
    saved = plain - ckpt
    pct = 100.0 * saved / plain if plain else 0.0
    print(f"  plain  peak RSS: {plain:8.1f} MiB")
    print(f"  ckpt   peak RSS: {ckpt:8.1f} MiB")
    print(f"  saved: {saved:8.1f} MiB ({pct:.0f}%)")
    if saved <= 0:
        print("  FAIL checkpointing did not lower the peak RSS")
        return False
    return True


# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", default="all", choices=["all", "mem"])
    p.add_argument("--checkpoint", default="on", choices=["on", "off"])
    p.add_argument("--grad-only", action="store_true",
                   help="skip the memory comparison")
    p.add_argument("--B", type=int, default=8)
    p.add_argument("--H", type=int, default=256)
    p.add_argument("--W", type=int, default=256)
    return p.parse_args()


def main():
    args = parse_args()
    if args.mode == "mem":
        measure_memory_child(args)
        return

    print("MPADMMNet gradient-checkpointing gate")
    print(f"torch {torch.__version__}")
    ok = True

    print("\n[1] gradient equivalence (plain vs checkpointed, 96x96, B=2)")
    f, lab, msk = make_inputs(2, 96, 96, N_PHASE)
    ok &= test_gradient_equivalence(f, lab, msk)

    if not args.grad_only:
        print(f"\n[2] peak-RSS comparison (B={args.B}, {args.H}x{args.W})")
        ok &= test_memory(args.B, args.H, args.W)

    print("\n" + ("PASS" if ok else "FAIL"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
