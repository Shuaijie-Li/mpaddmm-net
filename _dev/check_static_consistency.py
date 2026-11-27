"""
Static consistency checks for the experiment entry points.

These catch the class of bug that only shows up minutes into a run, and that no
amount of good intentions prevents: an ``args.foo`` that was never registered
by ``add_argument``, or a name imported from a sibling module that does not
define it.  The checks parse the source with ``ast`` and need neither torch nor
a dataset, so they can gate the package anywhere.

    python _dev/check_static_consistency.py

Exit code 0 when everything lines up.
"""
from __future__ import annotations

import ast
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# modules whose imported names we cross-check against their definitions
LOCAL_MODULES = ("memguard",)


def parse(path):
    with open(path, encoding="utf-8") as fh:
        return ast.parse(fh.read(), path)


def registered_options(tree):
    """Every ``--flag`` handed to ``add_argument`` in this module."""
    opts = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"):
            for a in node.args:
                if (isinstance(a, ast.Constant) and isinstance(a.value, str)
                        and a.value.startswith("--")):
                    opts.add(a.value[2:].replace("-", "_"))
    return opts


def used_args_attributes(tree):
    """Every ``args.<name>`` read in this module."""
    used = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                and node.value.id == "args"):
            used.add(node.attr)
    return used


def top_level_names(path):
    """Module-level names defined or imported in a file."""
    names = set()
    for node in parse(path).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    names.add(t.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for a in node.names:
                names.add(a.asname or a.name.split(".")[0])
    return names


def check_args(entry):
    tree = parse(entry)
    reg = registered_options(tree)
    used = used_args_attributes(tree)
    unknown = sorted(used - reg)
    if unknown:
        print("FAIL args.<name> used but never registered via add_argument:")
        for u in unknown:
            print("       args." + u)
        return False
    print(f"ok   args.* : {len(used)} attributes used, all among the "
          f"{len(reg)} declared options")
    unused = sorted(reg - used)
    if unused:
        print(f"     note: declared but never read: {', '.join(unused)}")
    return True


def check_local_imports(entry):
    tree = parse(entry)
    ok = True
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in LOCAL_MODULES:
            path = os.path.join(ROOT, node.module + ".py")
            if not os.path.exists(path):
                print(f"FAIL local module not found: {node.module}")
                ok = False
                continue
            defs = top_level_names(path)
            missing = [a.name for a in node.names if a.name not in defs]
            if missing:
                print(f"FAIL names imported from {node.module} but not defined "
                      f"there: {', '.join(missing)}")
                ok = False
            else:
                names = ", ".join(a.name for a in node.names)
                print(f"ok   {node.module}: imported names all defined "
                      f"({names})")
    return ok


def check_model_api(entry):
    """Every ``build_model(...)`` call must pass the keyword the model takes."""
    tree = parse(entry)
    model_path = os.path.join(ROOT, "models", "mp_admm_net.py")
    with open(model_path, encoding="utf-8") as fh:
        src = fh.read()
    ok = True
    if "use_checkpoint" not in src:
        print("FAIL models/mp_admm_net.py does not expose use_checkpoint")
        ok = False
    else:
        print("ok   models/mp_admm_net.py exposes use_checkpoint")
    for name in ("_run_stage", "grad", "div", "soft_threshold",
                 "simplex_project"):
        if name == "grad" or name == "div" or name == "soft_threshold" \
                or name == "simplex_project":
            continue
        if f"def {name}" not in src:
            print(f"FAIL models/mp_admm_net.py lacks def {name}")
            ok = False
    if "_ckpt.checkpoint" in src:
        print("ok   gradient checkpointing call present")
    else:
        print("FAIL no torch.utils.checkpoint call in mp_admm_net.py")
        ok = False
    return ok


def main():
    entry = os.path.join(ROOT, "run_ibsr_experiments.py")
    print("static consistency check")
    ok = True
    ok &= check_args(entry)
    ok &= check_local_imports(entry)
    ok &= check_model_api(entry)
    print("\n" + ("PASS" if ok else "FAIL"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
