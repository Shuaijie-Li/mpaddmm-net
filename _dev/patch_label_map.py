"""One-off patch: add an explicit ``--label-map`` override everywhere.

Run from the project root:

    python _dev/patch_label_map.py
"""
import io
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)


def patch(path, subs):
    with io.open(path, encoding="utf-8") as f:
        s = f.read()
    for old, new in subs:
        n = s.count(old)
        if n != 1:
            raise SystemExit(f"[{path}] expected 1 match, found {n} for:\n{old[:120]}")
        s = s.replace(old, new)
    with io.open(path, "w", encoding="utf-8") as f:
        f.write(s)
    print(f"patched {path}")


# --------------------------------------------------------------------------- #
# 1. data/ibsr_loader.py
# --------------------------------------------------------------------------- #
loader_subs = []

loader_subs.append((
    '    "load_volume", "volume_spacing", "normalize_intensity", "infer_label_map",',
    '    "load_volume", "volume_spacing", "normalize_intensity", "infer_label_map",\n'
    '    "parse_label_map",',
))

_parse_fn = '''def parse_label_map(spec: Optional[str]) -> Optional[Dict[int, int]]:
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
    for tok in re.split(r"[,;\\s]+", spec):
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


'''
loader_subs.append((
    "def infer_label_map(vol: np.ndarray, seg: np.ndarray,",
    _parse_fn + "def infer_label_map(vol: np.ndarray, seg: np.ndarray,",
))

loader_subs.append((
    '''def diagnose_subject(subject_dir: str) -> dict:
    """Return a JSON-serialisable summary of what one subject actually holds."""''',
    '''def diagnose_subject(subject_dir: str,
                     label_map: Optional[Dict[int, int]] = None) -> dict:
    """Return a JSON-serialisable summary of what one subject actually holds.

    ``label_map`` (a ``code -> phase`` dict) overrides the intensity-based
    inference.  Either way the inferred mapping is reported under
    ``"inferred_map"`` and the one actually used under ``"used_map"`` so the
    two can be compared before launching a full experiment.
    """''',
))

loader_subs.append((
    '''    mapping, _ = infer_label_map(vol, seg)
    info["inferred_map"] = {int(k): int(v) for k, v in mapping.items()}
    info["inferred_names"] = {
        int(k): PHASE_NAMES[int(v)] for k, v in mapping.items()
        if 0 <= int(v) < len(PHASE_NAMES)}
    return info''',
    '''    mapping, _ = infer_label_map(vol, seg)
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
    return info''',
))

loader_subs.append((
    '''def diagnose_root(root: str, verbose: bool = True) -> List[dict]:
    out = []
    for sid, d in list_subjects(root):
        info = diagnose_subject(d)''',
    '''def diagnose_root(root: str, verbose: bool = True,
                  label_map: Optional[Dict[int, int]] = None) -> List[dict]:
    out = []
    for sid, d in list_subjects(root):
        info = diagnose_subject(d, label_map=label_map)''',
))

patch("data/ibsr_loader.py", loader_subs)

# --------------------------------------------------------------------------- #
# 2. run_ibsr_experiments.py
# --------------------------------------------------------------------------- #
exp_subs = []

exp_subs.append((
    "from data.ibsr_loader import (IBSRSlicesDataset, list_subjects, leave_one_out,\n"
    "                              PHASE_NAMES)",
    "from data.ibsr_loader import (IBSRSlicesDataset, list_subjects, leave_one_out,\n"
    "                              parse_label_map, PHASE_NAMES)",
))

exp_subs.append((
    '    p.add_argument("--min-brain-fraction", type=float, default=0.15)',
    '    p.add_argument("--min-brain-fraction", type=float, default=0.15)\n'
    '    p.add_argument("--label-map", type=str, default="",\n'
    '                   help="manual code:phase map such as \'3:1,2:2,1:3\' "\n'
    '                        "(0 bg, 1 CSF, 2 GM, 3 WM); empty = infer from "\n'
    '                        "the mean T1 intensity of every code")',
))

exp_subs.append((
    '''    ds = IBSRSlicesDataset(args.root, subject_ids=ids, slice_axis=args.slice_axis,
                           min_brain_voxels=args.min_brain_voxels,
                           min_brain_fraction=args.min_brain_fraction)''',
    '''    label_map = parse_label_map(getattr(args, "label_map", ""))
    if label_map:
        print(f"using manual label map: {label_map}")
    ds = IBSRSlicesDataset(args.root, subject_ids=ids, slice_axis=args.slice_axis,
                           min_brain_voxels=args.min_brain_voxels,
                           min_brain_fraction=args.min_brain_fraction,
                           label_map=label_map)''',
))

patch("run_ibsr_experiments.py", exp_subs)
print("done")
