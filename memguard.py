"""
Pre-flight RAM guard and memory reporting for the IBSR experiments.

Kept in a module of its own, with no torch import, for one reason: the guard is
the piece that has to be *right*, and this way it can be unit-tested (see
``_dev/test_memory_guard.py``) on a machine where torch is not installed.

What it protects against
------------------------
``run_ibsr_experiments.py`` caches every scored slice in RAM (~576 KiB per
256x256 slice; ~1.0 GiB for a full 18-subject IBSR run).  If the machine runs
out of memory while loading, numpy reports the *last* small allocation it could
not satisfy -- typically::

    Unable to allocate 4.00 MiB for an array with shape (4, 2, 256, 256)

which reads like a trivial allocation and sends you hunting for a leak.  The
guard removes that failure mode by reading the NIfTI **headers** first, which
costs about 0.1 s and 1.3 MiB per subject, predicting the cache exactly from the
voxel count and the real per-slice byte cost, and lowering the slice count until
it fits the free memory minus a headroom for torch and matplotlib.
"""
from __future__ import annotations

import os
import sys

import numpy as np

from data.ibsr_loader import (find_subject_dir, plan_subject_slices,
                              cached_slice_bytes)

__all__ = ["rss_mib", "peak_rss_mib", "available_mib", "plan_cache_mib",
           "slices_to_fit", "plan_subjects", "apply_memory_guard",
           "report_memory"]


# --------------------------------------------------------------------------- #
def rss_mib():
    """Resident set size of this process in MiB, or None if unavailable."""
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / 2 ** 20
    except Exception:
        return None


def peak_rss_mib():
    """Peak resident set size of this process in MiB, or None if unavailable.

    The peak is what matters for an out-of-memory diagnosis: it is the high
    water mark the OS had to keep for us.  Read from ``/proc/self/status``
    (``VmHWM``) on Linux and from ``GetProcessMemoryInfo`` on Windows, so the
    Windows console reports the same quantity as the Linux one.
    """
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return float(line.split()[1]) / 1024.0
    except Exception:
        pass
    try:                                             # Windows
        import ctypes
        import ctypes.wintypes as wt

        class _PMC(ctypes.Structure):
            _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]

        pmc = _PMC()
        pmc.cb = ctypes.sizeof(_PMC)
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.windll.kernel32.GetCurrentProcess(),
            ctypes.byref(pmc), pmc.cb)
        if ok:
            return pmc.PeakWorkingSetSize / 2 ** 20
    except Exception:
        pass
    return rss_mib()


def available_mib():
    """Free physical memory in MiB, or None when psutil is missing."""
    try:
        import psutil
        return float(psutil.virtual_memory().available) / 2 ** 20
    except Exception:
        return None


def plan_cache_mib(plans, n_phase, per_subject=0):
    """Predicted RAM of the slice cache, from headers only (no data read)."""
    total = 0
    for p in plans.values():
        n = p["n_slices"] if per_subject <= 0 else min(p["n_slices"], per_subject)
        total += n * cached_slice_bytes(p["h"], p["w"], n_phase)
    return total / 2 ** 20


def slices_to_fit(plans, budget_mib, n_phase):
    """Largest uniform slices-per-subject cap whose cache fits the budget.

    The cache grows monotonically with the cap, so the answer is the biggest
    value that still fits -- i.e. the *least* subsampling the machine allows.
    Returns 0 when even the full slice set fits (nothing to trim).
    """
    hi = max(p["n_slices"] for p in plans.values()) if plans else 0
    if hi == 0:
        return 0
    if plan_cache_mib(plans, n_phase, 0) <= budget_mib:
        return 0
    for m in range(hi - 1, 0, -1):
        if plan_cache_mib(plans, n_phase, m) <= budget_mib:
            return m
    return 1          # even a single slice per subject exceeds the budget


def plan_subjects(root, ids):
    """Header-only slice plans for ``ids``; failures are reported, not fatal."""
    plans = {}
    for sid in ids:
        try:
            plans[sid] = plan_subject_slices(find_subject_dir(root, sid))
        except Exception as exc:
            print(f"[RAM] could not read the header of {sid}: {exc}")
    return plans


def apply_memory_guard(args, ids, n_phase):
    """Decide how many slices per subject fit in RAM *before* allocating.

    This is the fix for the ``numpy ... Unable to allocate 4.00 MiB`` crash: the
    old code loaded every slice of every subject first and only then discovered
    that the machine had no memory left.  The guard reads NIfTI headers only,
    predicts the cache size, and (in ``auto`` mode) lowers the slice count until
    it fits the free memory minus a headroom for torch and matplotlib.
    """
    plans = plan_subjects(args.root, ids)
    if not plans:
        return {"plans": {}, "slices_per_subject": args.max_slices_per_subject}
    full = plan_cache_mib(plans, n_phase)
    n_slices = sum(p["n_slices"] for p in plans.values())
    avail = available_mib()
    print(f"[RAM] {len(plans)} subjects, up to {n_slices} slices -> "
          f"cache would need {full:.0f} MiB"
          + (f";  free physical memory {avail:.0f} MiB" if avail else
             " (install psutil for a free-memory figure)"))

    requested = int(args.max_slices_per_subject or 0)
    info = {"plans": {k: dict(v) for k, v in plans.items()},
            "requested_slices_per_subject": requested,
            "full_cache_mib": round(full, 1),
            "available_mib": None if avail is None else round(avail, 1),
            "guard": args.mem_guard,
            "slices_per_subject": requested}
    if args.mem_guard == "off" or avail is None:
        if args.mem_guard != "off":
            print("[RAM] psutil not installed, so the guard cannot size the "
                  "cache; install it with  python -m pip install psutil")
        return info

    budget = max(256.0, avail - float(args.ram_headroom_mib))
    already = plan_cache_mib(plans, n_phase, requested) if requested else full
    if already <= budget:
        print(f"[RAM] OK: {already:.0f} MiB stays under the {budget:.0f} MiB "
              f"budget (free {avail:.0f} MiB minus {args.ram_headroom_mib} MiB "
              f"headroom for torch / matplotlib).")
        return info

    fit = slices_to_fit(plans, budget, n_phase)
    need = (f"the cache needs {already:.0f} MiB but only {budget:.0f} MiB "
            f"(free {avail:.0f} MiB - {args.ram_headroom_mib} MiB headroom) is "
            f"available")
    if args.mem_guard == "strict":
        sys.exit(f"[RAM] ERROR: {need}.\n"
                 f"         Either re-run with  --max-slices-per-subject {fit}"
                 f"  (keeps {fit} evenly spaced slices per subject), or close "
                 f"other programs (PyCharm alone often holds 1-2 GiB and the "
                 f"console of PyCharm is itself a JVM), or set --mem-guard auto "
                 f"to let the script decide.")
    if requested and requested <= fit:
        print(f"[RAM] WARNING: {need}.  Keeping your --max-slices-per-subject "
              f"{requested}; this may still fail on a loaded machine.")
        return info
    print(f"[RAM] AUTO-SUBSAMPLE: {need}, so only {fit} evenly spaced slices per "
          f"subject will be used (cache ~{plan_cache_mib(plans, n_phase, fit):.0f} "
          f"MiB).\n"
          f"      The protocol for this run is therefore 'LOOCV over the "
          f"subsampled {fit}-slice slab'.  State that in the paper, or re-run on "
          f"a machine with more free RAM / with --mem-guard off to score every "
          f"slice.")
    info["slices_per_subject"] = fit
    return info


def report_memory(ds, note=""):
    """Print the size of the in-RAM slice cache and warn if it is dominant."""
    cache = sum(int(np.asarray(s[k]).nbytes)
                for s in ds.samples for k in ("image", "label", "mask"))
    used = rss_mib()
    peak = peak_rss_mib()
    msg = (f"[RAM] cache {cache / 2 ** 20:7.0f} MiB for {len(ds):4d} slices"
           + (f"   RSS {used:6.0f} MiB" if used else "")
           + (f"   peak RSS {peak:6.0f} MiB" if peak else ""))
    print(msg + (f"   {note}" if note else ""))
    try:
        import psutil
        avail = psutil.virtual_memory().available / 2 ** 20
        if cache / 2 ** 20 > 0.5 * avail:
            print(f"[RAM] WARNING: the slice cache alone exceeds half of the "
                  f"{avail:.0f} MiB currently available.  Re-run with "
                  f"--max-slices-per-subject 40, or close other programs "
                  f"(PyCharm itself holds ~1 GiB).")
    except Exception:
        pass
