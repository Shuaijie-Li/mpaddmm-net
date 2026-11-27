"""
IBSR (Internet Brain Segmentation Repository) data access for MPADMM-Net.

Directory layouts supported
---------------------------
(1) per-subject folders (the usual ``IBSR_nifti_stripped`` release)::

        <root>/IBSR_01/IBSR_01_ana_strip.nii.gz
        <root>/IBSR_01/IBSR_01_segTRI_ana.nii.gz
        <root>/IBSR_02/...
(2) a flat folder that holds every subject's files directly under ``<root>``.

Files whose name starts with ``._`` (macOS resource forks) or ``.`` are ignored
on purpose -- nibabel aborts with ``ImageFileError: ... is not a gzip file`` on
them.

Tissue coding
-------------
The expert TRI ground truth stores integer tissue codes.  The classic release
codes ``0 = background, 1 = CSF, 2 = GM, 3 = WM``, but copies circulating in the
wild are not all identical.  Instead of hard-coding a single guess this module

  * exposes :data:`IBSR_LABEL_MAP` for an explicit mapping, and
  * provides :func:`infer_label_map`, which recovers the code -> tissue
    assignment from the *mean T1 intensity* of every code (white matter is the
    brightest tissue, CSF the darkest, grey matter in between).  That ordering
    is stable across IBSR releases, so a reversed label file cannot silently
    wreck an experiment.

Canonical 4-phase semantics used throughout the paper::

    phase 0 : background   (extracranial tissue after skull stripping; the TRI
                            annotation also absorbs sulcal CSF into code 0)
    phase 1 : CSF          (ventricular / deep cerebrospinal fluid)
    phase 2 : GM           (grey matter)
    phase 3 : WM           (white matter)

Run ``python diagnose_ibsr.py --root <root>`` to print the true contents of a
particular copy before launching a full experiment.
"""

from __future__ import annotations

import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:                                   # nibabel is only required for IBSR data
    import nibabel as nib
except Exception:                      # pragma: no cover
    nib = None

try:                                   # torch is optional: diagnostics run on numpy
    import torch
    from torch.utils.data import Dataset
    _HAS_TORCH = True
except Exception:                      # pragma: no cover
    torch = None

    class Dataset:                     # stand-in so the class below still imports
        """Placeholder base class used when torch is not installed."""

    _HAS_TORCH = False


def _pack(arr: np.ndarray):
    """Return a torch tensor when torch is available, else the numpy array."""
    if _HAS_TORCH:
        return torch.from_numpy(np.ascontiguousarray(arr))
    return np.ascontiguousarray(arr)


# --------------------------------------------------------------------------- #
#  Canonical semantics
# --------------------------------------------------------------------------- #
PHASE_NAMES: Tuple[str, ...] = ("background", "CSF", "GM", "WM")
N_PHASE_IBSR: int = 4

# Canonical TRI coding shipped with the classic IBSR release.
IBSR_LABEL_MAP: Dict[int, int] = {0: 0, 1: 1, 2: 2, 3: 3}

_ANA_PATTERNS = (r".*ana_strip.*\.nii(\.gz)?$", r".*ana.*\.nii(\.gz)?$")
_SEG_PATTERNS = (r".*segtri.*\.nii(\.gz)?$", r".*seg.*\.nii(\.gz)?$")
_SID_RE = re.compile(r"(IBSR[_\-]?\d+)", re.IGNORECASE)

__all__ = [
    "PHASE_NAMES", "N_PHASE_IBSR", "IBSR_LABEL_MAP",
    "list_subjects", "find_subject_dir", "find_volume_paths",
    "load_volume", "volume_spacing", "normalize_intensity", "infer_label_map",
    "parse_label_map",
    "seg_slice_to_onehot", "load_subject_slices", "diagnose_subject",
    "diagnose_root", "IBSRSlicesDataset", "leave_one_out",
]


# --------------------------------------------------------------------------- #
#  File discovery
# --------------------------------------------------------------------------- #
def _visible(d: str) -> List[str]:
    """List a directory, skipping macOS resource forks and hidden files."""
    return sorted(f for f in os.listdir(d)
                  if not f.startswith("._") and not f.startswith("."))


def _match(files: Sequence[str], patterns: Sequence[str],
           exclude: Sequence[str] = ()) -> Optional[str]:
    rx_excl = [re.compile(p, re.IGNORECASE) for p in exclude]
    for pat in patterns:
        rx = re.compile(pat, re.IGNORECASE)
        for f in files:
            if rx.search(f) and not any(e.search(f) for e in rx_excl):
                return f
    return None


def _sid_of(name: str) -> Optional[str]:
    m = _SID_RE.search(name)
    return m.group(1) if m else None


def list_subjects(root: str) -> List[Tuple[str, str]]:
    """Return ``[(subject_id, directory), ...]`` for every subject under root.

    Handles both the per-subject-folder layout and the flat layout.  The
    subject id is normalised to the ``IBSR_XX`` form when possible.
    """
    root = str(root)
    if not os.path.isdir(root):
        raise FileNotFoundError(f"IBSR root not found: {root}")
    names = _visible(root)

    subs: List[Tuple[str, str]] = []
    for n in names:
        p = os.path.join(root, n)
        if os.path.isdir(p):
            subs.append((_sid_of(n) or n, p))
    if subs:
        return subs

    # flat layout: every subject's files sit directly under root
    sids = sorted({s for s in (_sid_of(f) for f in names) if s})
    return [(s, root) for s in sids]


def find_subject_dir(root: str, sid: str) -> str:
    for s, d in list_subjects(root):
        if s.lower() == str(sid).lower():
            return d
    raise KeyError(f"subject {sid!r} not found under {root}")


def find_volume_paths(subject_dir: str) -> Tuple[str, Optional[str]]:
    """Return ``(anatomy_path, segmentation_path_or_None)`` for one subject."""
    files = _visible(subject_dir)
    ana = _match(files, _ANA_PATTERNS, exclude=_SEG_PATTERNS)
    seg = _match(files, _SEG_PATTERNS)
    if ana is None:
        raise FileNotFoundError(
            f"no anatomy (ana_strip) volume found in {subject_dir}")
    return (os.path.join(subject_dir, ana),
            os.path.join(subject_dir, seg) if seg else None)


# --------------------------------------------------------------------------- #
#  Volume I/O and preprocessing
# --------------------------------------------------------------------------- #
def load_volume(path: str, dtype=np.float32) -> np.ndarray:
    """Load a NIfTI volume as a 3-D array (symmetrically squeezed)."""
    if nib is None:
        raise ImportError("nibabel is required to read IBSR NIfTI volumes; "
                          "install it with `pip install nibabel`")
    img = nib.load(str(path))
    data = np.asanyarray(img.dataobj)
    data = np.squeeze(data)
    if data.ndim == 4 and data.shape[-1] == 1:
        data = data[..., 0]
    if data.ndim != 3:
        raise ValueError(
            f"expected a 3-D volume, got shape {tuple(data.shape)} from {path}")
    return data.astype(dtype)


def volume_spacing(path: str) -> Tuple[float, float, float]:
    """Voxel size (mm) of a NIfTI volume; falls back to (1,1,1)."""
    if nib is None:
        return (1.0, 1.0, 1.0)
    try:
        hdr = nib.load(str(path)).header
        z = tuple(float(v) for v in hdr.get_zooms()[:3])
        return z if len(z) == 3 else (1.0, 1.0, 1.0)
    except Exception:
        return (1.0, 1.0, 1.0)


def normalize_intensity(vol: np.ndarray, lo: float = 1.0, hi: float = 99.0,
                        eps: float = 1e-8) -> np.ndarray:
    """Robust min-max normalisation of the *foreground* to [0, 1].

    Percentile clipping (1 %-99 %) is used instead of the plain min/max so a
    handful of bright artefacts cannot squash the tissue contrast.
    """
    v = np.asarray(vol, dtype=np.float32)
    fg = v[v > 0]
    if fg.size < 16:
        m = float(v.max()) if v.size else 1.0
        return (v / (m + eps)).astype(np.float32)
    p_lo, p_hi = np.percentile(fg, [lo, hi])
    if p_hi - p_lo < eps:
        p_hi = p_lo + 1.0
    v = (v - p_lo) / (p_hi - p_lo + eps)
    return np.clip(v, 0.0, 1.0).astype(np.float32)


# --------------------------------------------------------------------------- #
#  Label handling
# --------------------------------------------------------------------------- #
def parse_label_map(spec: Optional[str]) -> Optional[Dict[int, int]]:
    """Parse a ``"CODE:PHASE"`` label-map spec such as ``"3:1,2:2,1:3"``.

    ``CODE`` is the integer stored in the IBSR ``segTRI`` volume and ``PHASE``
    is the canonical tissue id used throughout this project (``0`` background,
    ``1`` CSF, ``2`` GM, ``3`` WM).  Entries may be separated by commas,
    semicolons or whitespace, and ``CODE=PHASE`` / ``CODE->PHASE`` are accepted
    as well.  An empty string, ``"auto"`` or ``"infer"`` returns ``None``,
    meaning "infer the mapping from the mean T1 intensity of every code".
    """
    if spec is None:
        return None
    spec = str(spec).strip()
    if not spec or spec.lower() in ("auto", "none", "infer"):
        return None
    out: Dict[int, int] = {}
    for tok in re.split(r"[,;\s]+", spec):
        if not tok:
            continue
        if "->" in tok:
            a, b = tok.split("->", 1)
        elif ":" in tok:
            a, b = tok.split(":", 1)
        elif "=" in tok:
            a, b = tok.split("=", 1)
        else:
            raise ValueError(
                f"cannot parse label-map entry {tok!r}; expected CODE:PHASE")
        out[int(a)] = int(b)
    if not out:
        raise ValueError(f"empty label-map spec {spec!r}")
    return out


def infer_label_map(vol: np.ndarray, seg: np.ndarray,
                    n_tissue: int = 3) -> Tuple[Dict[int, int], Dict[int, float]]:
    """Recover ``code -> tissue`` from the mean intensity of every label code.

    White matter is the brightest tissue in T1, CSF the darkest and grey matter
    in between, so ranking the codes by mean intensity gives a mapping that is
    robust to reversed label files.

    Returns ``(mapping, mean_intensity_per_code)`` where the tissue ids follow
    the canonical semantics 3 = WM, 2 = GM, 1 = CSF, 0 = background.
    """
    codes = [int(c) for c in np.unique(seg) if int(c) != 0]
    means = {c: float(vol[seg == c].mean()) for c in codes}
    order = sorted(means, key=lambda c: -means[c])       # brightest first
    tissue_ids = [3, 2, 1][:n_tissue]
    mapping: Dict[int, int] = {0: 0}
    for code, tissue in zip(order[:n_tissue], tissue_ids):
        mapping[code] = tissue
    for c in codes:                                       # leftovers -> background
        mapping.setdefault(c, 0)
    return mapping, means


def seg_slice_to_onehot(seg_slice: np.ndarray, label_map: Dict[int, int],
                        n_phase: int = N_PHASE_IBSR,
                        dtype=np.float32) -> np.ndarray:
    """Map an integer label slice to an ``[n_phase, H, W]`` one-hot tensor.

    ``dtype`` defaults to float32 for backward compatibility; the IBSR loader
    asks for uint8 to keep the in-RAM slice cache small.
    """
    oh = np.zeros((n_phase,) + seg_slice.shape, dtype=dtype)
    for code, phase in label_map.items():
        if 0 <= int(phase) < n_phase:
            oh[int(phase)][seg_slice == code] = 1.0
    return oh


# --------------------------------------------------------------------------- #
#  Slice extraction
# --------------------------------------------------------------------------- #
def _plane(vol: np.ndarray, z: int, axis: int) -> np.ndarray:
    """Return plane ``z`` along ``axis`` as a *view* (never a copy).

    ``vol[(slice(None),) * axis + (z,)]`` is ~50x cheaper than
    ``np.take(vol, z, axis=axis)`` and allocates nothing, which matters because
    the area scan and the extraction loop both touch every slice.
    """
    return vol[(slice(None),) * int(axis) + (int(z),)]


def plan_subject_slices(subject_dir: str, slice_axis: int = -1) -> dict:
    """Header-only slice plan: how many slices, and how big each one is.

    Reads the NIfTI header (a few hundred bytes) and never touches the voxel
    data, so it is safe to call for every subject before deciding how much RAM
    the run will need.
    """
    ana_path, _ = find_volume_paths(subject_dir)
    import nibabel as nib
    img = nib.load(ana_path)
    try:
        shape = tuple(int(s) for s in img.shape[:3])
    finally:
        # Release the file handle: we only needed the header.
        try:
            img.uncache()
        except Exception:
            pass
    spacing = volume_spacing(ana_path)
    axis = int(np.argmax(spacing)) if slice_axis < 0 else int(slice_axis)
    plane = [shape[i] for i in range(3) if i != axis]
    if len(plane) != 2:
        plane = [shape[0], shape[1]]
    return {"n_slices": shape[axis], "h": plane[0], "w": plane[1],
            "axis": axis, "shape": shape, "spacing": spacing}


def cached_slice_bytes(h: int, w: int, n_phase: int = N_PHASE_IBSR) -> int:
    """Bytes one cached slice costs: float32 image + uint8 one-hot + bool mask.

    This mirrors exactly what :func:`load_subject_slices` stores (4 + N + 1
    bytes per voxel), so the estimate below is not a guess.
    """
    return (4 + int(n_phase) + 1) * int(h) * int(w)


def load_subject_slices(subject_dir: str,
                        slice_axis: int = -1,
                        min_brain_voxels: int = 300,
                        min_brain_fraction: float = 0.15,
                        label_map: Optional[Dict[int, int]] = None,
                        lo: float = 1.0, hi: float = 99.0,
                        mask_mode: str = "brain",
                        max_slices: int = 0,
                        return_meta: bool = False):
    """Load one subject as a list of 2-D slices.

    Parameters
    ----------
    slice_axis : int
        Axis the axial slices are taken along.  The default ``-1`` auto-detects
        the through-plane axis from the largest voxel spacing (the slice
        thickness) in the NIfTI header; this works for both the common
        ``(256, 256, 128)`` (axis 2) and the reoriented ``(256, 128, 256)``
        (axis 1) IBSR layouts.  Explicit non-negative values (0/1/2) override
        auto-detection.
    min_brain_voxels : int
        Absolute floor on the brain area of a kept slice.
    min_brain_fraction : float
        A slice is kept only if its brain area reaches this fraction of the
        largest slice; this removes the near-pole slices that carry almost no
        tissue and would otherwise inject meaningless Dice values.
    max_slices : int
        ``0`` keeps every surviving slice.  A positive value keeps that many
        evenly spaced slices; on a 256x128x256 volume this is the cheapest way
        to cut both RAM and CPU time (the metrics and the protocol then refer
        to a subsampled slab, which must be stated in the paper).
    label_map : dict or None
        Explicit ``code -> phase`` mapping; inferred from intensity when None.
    mask_mode : {"brain", "full"}
        ``"brain"``: mask is the labelled brain (``seg > 0``) and phase 0 is
        forced outside it.  ``"full"``: the whole image sits in the mask and
        phase 0 competes as an ordinary class.

    Returns
    -------
    list of dict with keys ``image`` [1,H,W], ``label`` [N,H,W], ``mask``
    [1,H,W], ``slice_index``.  With ``return_meta=True`` a ``(list, meta)``
    tuple is returned.
    """
    ana_path, seg_path = find_volume_paths(subject_dir)
    vol = normalize_intensity(load_volume(ana_path), lo, hi)
    seg = load_volume(seg_path, dtype=np.int64) if seg_path else None

    if seg is not None and seg.shape != vol.shape:
        raise ValueError(
            f"anatomy {tuple(vol.shape)} and labels {tuple(seg.shape)} differ "
            f"for {subject_dir}; resample/reorient them onto one grid first.")

    mapping = dict(label_map) if label_map is not None else None
    if seg is not None and mapping is None:
        mapping, _ = infer_label_map(vol, seg)
    if mapping is None:
        mapping = {0: 0}

    spacing = volume_spacing(ana_path)
    # ---- auto-detect through-plane axis from voxel spacing ----
    if slice_axis < 0:
        axis = int(np.argmax(spacing))          # largest spacing = slice thick
    else:
        axis = slice_axis
    plane_spacing = tuple(s for i, s in enumerate(spacing) if i != axis)
    if len(plane_spacing) != 2:
        plane_spacing = (1.0, 1.0)

    # ---- brain area of every slice, used to drop the near-pole ones ----
    area = []
    for z in range(vol.shape[axis]):
        if seg is not None:
            area.append(int((_plane(seg, z, axis) > 0).sum()))
        else:
            area.append(int((_plane(vol, z, axis) > 0.05).sum()))
    area_max = max(area) if area else 0
    area_thr = max(int(min_brain_voxels), int(min_brain_fraction * area_max))

    out: List[dict] = []
    for z in range(vol.shape[axis]):
        if area[z] < area_thr:
            continue
        sl = _plane(vol, z, axis)
        if seg is not None:
            ss = _plane(seg, z, axis)
            brain = ss > 0
        else:
            ss = None
            brain = sl > 0.05

        if mask_mode == "full":
            mask = np.ones(sl.shape, dtype=bool)
        else:
            mask = brain

        # Memory: the one-hot label is stored as uint8 and the mask as bool,
        # i.e. 262 KiB + 64 KiB instead of 1 MiB + 256 KiB per 256x256 slice.
        # The full 18-subject cache drops from ~2.8 GiB to ~0.7 GiB; every
        # consumer casts back to float before doing arithmetic.
        gt = (seg_slice_to_onehot(ss, mapping, dtype=np.uint8) if ss is not None
              else np.zeros((N_PHASE_IBSR,) + sl.shape, dtype=np.uint8))

        out.append({
            "image": _pack(sl[None].astype(np.float32)),
            "label": _pack(gt),
            "mask": _pack(mask[None]),
            "slice_index": int(z),
        })

    if max_slices and len(out) > int(max_slices):
        idx = np.unique(np.linspace(0, len(out) - 1,
                                    int(max_slices)).round().astype(int))
        out = [out[i] for i in idx]

    if return_meta:
        meta = {
            "subject": os.path.basename(os.path.normpath(subject_dir)),
            "dir": str(subject_dir),
            "ana": ana_path,
            "seg": seg_path,
            "shape": tuple(int(s) for s in vol.shape),
            "spacing": tuple(float(s) for s in spacing),
            "plane_spacing": tuple(float(s) for s in plane_spacing),
            "slice_axis": int(axis),
            "label_map": {int(k): int(v) for k, v in mapping.items()},
            "area_threshold": int(area_thr),
            "n_slices": len(out),
            "mask_mode": mask_mode,
        }
        return out, meta
    return out


# --------------------------------------------------------------------------- #
#  Diagnostics
# --------------------------------------------------------------------------- #
def diagnose_subject(subject_dir: str,
                     label_map: Optional[Dict[int, int]] = None) -> dict:
    """Return a JSON-serialisable summary of what one subject actually holds.

    ``label_map`` (a ``code -> phase`` dict) overrides the intensity-based
    inference.  Either way the inferred mapping is reported under
    ``"inferred_map"`` and the one actually used under ``"used_map"`` so the
    two can be compared before launching a full experiment.
    """
    info: dict = {"dir": str(subject_dir)}
    ana_path, seg_path = find_volume_paths(subject_dir)
    vol = load_volume(ana_path, dtype=np.float32)
    info.update({"ana": ana_path, "seg": seg_path,
                 "shape": tuple(int(s) for s in vol.shape),
                 "spacing": tuple(float(s) for s in volume_spacing(ana_path))})
    if seg_path is None:
        info["error"] = "no segmentation volume"
        return info

    seg = load_volume(seg_path, dtype=np.int64)
    info["seg_shape"] = tuple(int(s) for s in seg.shape)
    codes = [int(c) for c in np.unique(seg)]
    info["codes"] = codes
    info["voxel_counts"] = {c: int((seg == c).sum()) for c in codes}

    vn = normalize_intensity(vol)
    info["mean_intensity"] = {c: float(vn[seg == c].mean()) for c in codes}
    mapping, _ = infer_label_map(vol, seg)
    info["inferred_map"] = {int(k): int(v) for k, v in mapping.items()}
    info["inferred_names"] = {
        int(k): PHASE_NAMES[int(v)] for k, v in mapping.items()
        if 0 <= int(v) < len(PHASE_NAMES)}
    if label_map is not None:                       # manual override wins
        used = {int(k): int(v) for k, v in label_map.items()}
        info["label_map_source"] = "manual"
    else:
        used = info["inferred_map"]
        info["label_map_source"] = "intensity"
    info["used_map"] = used
    info["used_names"] = {
        int(k): PHASE_NAMES[int(v)] for k, v in used.items()
        if 0 <= int(v) < len(PHASE_NAMES)}
    return info


def diagnose_root(root: str, verbose: bool = True,
                  label_map: Optional[Dict[int, int]] = None) -> List[dict]:
    out = []
    for sid, d in list_subjects(root):
        info = diagnose_subject(d, label_map=label_map)
        info["subject"] = sid
        out.append(info)
        if verbose:
            _print_info(info)
    return out


def _print_info(info: dict) -> None:
    print("=" * 72)
    print(f"subject : {info.get('subject')}   dir: {info.get('dir')}")
    print(f"anatomy : {info.get('ana')}")
    print(f"labels  : {info.get('seg')}")
    print(f"shape   : {info.get('shape')}   spacing: {info.get('spacing')}")
    if "error" in info:
        print(f"  !! {info['error']}")
        return
    codes = info.get("codes", [])
    vc = info.get("voxel_counts", {})
    mi = info.get("mean_intensity", {})
    print(f"  {'code':>5}{'voxels':>12}{'meanT1':>10}   inferred")
    names = info.get("inferred_names", {})
    for c in codes:
        print(f"  {c:>5}{vc.get(c, 0):>12,}{mi.get(c, 0.0):>10.3f}   "
              f"{names.get(c, '-')}")


# --------------------------------------------------------------------------- #
#  Datasets / cross-validation
# --------------------------------------------------------------------------- #
class IBSRSlicesDataset(Dataset):
    """A dataset of 2-D IBSR slices over a set of subjects."""

    def __init__(self, root: str,
                 subject_ids: Optional[Sequence[str]] = None,
                 slice_axis: int = -1,
                 min_brain_voxels: int = 300,
                 min_brain_fraction: float = 0.15,
                 label_map: Optional[Dict[int, int]] = None,
                 mask_mode: str = "brain",
                 max_slices_per_subject: int = 0):
        self.root = str(root)
        self.mask_mode = mask_mode
        subs = list_subjects(self.root)
        if subject_ids is not None:
            keep = {str(s).lower() for s in subject_ids}
            subs = [(s, d) for s, d in subs if s.lower() in keep]
        if not subs:
            raise ValueError(f"no subjects selected under {self.root}")

        self.metas: Dict[str, dict] = {}
        self.samples: List[dict] = []
        for sid, d in subs:
            slices, meta = load_subject_slices(
                d, slice_axis=slice_axis, min_brain_voxels=min_brain_voxels,
                min_brain_fraction=min_brain_fraction,
                label_map=label_map, mask_mode=mask_mode,
                max_slices=max_slices_per_subject, return_meta=True)
            self.metas[sid] = meta
            for s in slices:
                rec = dict(s)
                rec["subject"] = sid
                self.samples.append(rec)

        self.subject_ids = [s for s, _ in subs]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        return self.samples[idx]

    def subjects_with_slices(self) -> Dict[str, List[dict]]:
        """Group the loaded slices by subject (used for per-case metrics)."""
        grouped: Dict[str, List[dict]] = {s: [] for s in self.subject_ids}
        for s in self.samples:
            grouped[s["subject"]].append(s)
        return grouped


def leave_one_out(subject_ids: Sequence[str]):
    """Yield ``(train_ids, test_ids)`` for a leave-one-subject-out split."""
    ids = [str(s) for s in subject_ids]
    for i, sid in enumerate(ids):
        yield [s for j, s in enumerate(ids) if j != i], [sid]
