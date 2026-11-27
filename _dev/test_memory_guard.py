"""Unit tests for the pre-flight RAM guard used by run_ibsr_experiments.py.

Nothing is trained and no dataset and no torch is needed: the slice plans are
synthetic (they only carry the numbers the guard actually reads), and the
"free memory" reading is faked.  Four decisions are checked -- keep every
slice / lower the slice count / abort in strict mode / leave the request alone
when off -- plus the arithmetic each one has to satisfy.

    python _dev/test_memory_guard.py
"""
import argparse
import contextlib
import io
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import memguard as MG                     # noqa: E402
from data.ibsr_loader import cached_slice_bytes   # noqa: E402

N_PHASE = 4
# 18 subjects of the IBSR layout: 256x128x256 volumes, through-plane axis 1,
# i.e. 128 candidate slices of 256x256 per subject.
SYNTHETIC_PLANS = {f"IBSR_{i:02d}": {"n_slices": 128, "h": 256, "w": 256,
                                     "axis": 1}
                   for i in range(1, 19)}
IDS = sorted(SYNTHETIC_PLANS)


def make_args(**kw):
    d = dict(root="<synthetic>", slice_axis=-1, mem_guard="auto",
             ram_headroom_mib=900.0, max_slices_per_subject=0)
    d.update(kw)
    return argparse.Namespace(**d)


def run_guard(args, avail, plans=None):
    """Call apply_memory_guard with faked free memory (and faked plans)."""
    plans = SYNTHETIC_PLANS if plans is None else plans
    real_avail, real_plan = MG.available_mib, MG.plan_subjects
    MG.available_mib = lambda: avail
    MG.plan_subjects = lambda root, ids: {i: dict(plans[i]) for i in ids}
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            info = MG.apply_memory_guard(args, IDS, N_PHASE)
    except SystemExit as exc:
        return None, str(exc), buf.getvalue()
    finally:
        MG.available_mib, MG.plan_subjects = real_avail, real_plan
    return info, None, buf.getvalue()


def main():
    plans = SYNTHETIC_PLANS
    full = MG.plan_cache_mib(plans, N_PHASE)
    per_slice = cached_slice_bytes(256, 256, N_PHASE) / 2 ** 20
    n_all = sum(p["n_slices"] for p in plans.values())
    print(f"synthetic plans: {len(plans)} subjects x 128 slices = {n_all} slices, "
          f"{per_slice:.4f} MiB per slice, full cache {full:.0f} MiB")

    # 1) ample RAM -> every slice kept, the request is not modified
    info, err, out = run_guard(make_args(), 16000.0)
    assert err is None and info["slices_per_subject"] == 0, (info, err)
    assert "OK:" in out
    print("[1/4] ample RAM    -> keeps all 128 slices/subject            OK")

    # 2) tight RAM -> auto lowers the cap to the smallest one that fits
    avail, headroom = 1024.0, 900.0
    budget = max(256.0, avail - headroom)
    info, err, out = run_guard(make_args(ram_headroom_mib=headroom), avail)
    m = info["slices_per_subject"]
    assert err is None and 0 < m < 128, (info, err)
    assert MG.plan_cache_mib(plans, N_PHASE, m) <= budget, "cap does not fit"
    if m < 128:
        assert MG.plan_cache_mib(plans, N_PHASE, m + 1) > budget, "cap is not maximal"
    assert "AUTO-SUBSAMPLE" in out
    print(f"[2/4] tight RAM    -> lowers cap to {m}/subject "
          f"(cache {MG.plan_cache_mib(plans, N_PHASE, m):.0f} <= {budget:.0f} MiB)  OK")

    # 3) a requested cap above what fits must still be lowered
    info, err, out = run_guard(make_args(ram_headroom_mib=headroom,
                                         max_slices_per_subject=120), avail)
    assert err is None and info["slices_per_subject"] == m, info
    print("[3/4] user cap 120 -> still trimmed to what fits            OK")

    # 4) strict aborts with the exact fix; off leaves everything alone
    _, err, out = run_guard(make_args(mem_guard="strict", ram_headroom_mib=headroom), avail)
    assert err and "--max-slices-per-subject" in err, err
    info, err, out = run_guard(make_args(mem_guard="off", max_slices_per_subject=7), avail)
    assert err is None and info["slices_per_subject"] == 7, (info, err)
    print("[4/4] strict/off   -> aborts with the fix / request untouched OK")

    print("\nall memory-guard checks passed")


if __name__ == "__main__":
    main()
