# -*- coding: utf-8 -*-
"""
One-shot path fixer for the MPADMM-Net project.

Rewrites every hard-coded data-root path in the project from the drive
letter F: to the drive letter E:, i.e. it turns

    <F>:/IBSR_nifti_stripped      into      <E>:/IBSR_nifti_stripped

inside *.py, *.bat, *.cmd, *.md, *.txt and *.json files of the project tree.
The substitution happens at the byte level, so it never disturbs the file
encoding (UTF-8, GBK and ANSI all keep working) and it is safe to run twice.
The script skips itself.

Usage
-----
    python replace_paths.py                 # fix the folder this script sits in
    python replace_paths.py E:/MPADMM-Net   # or point it at the project root

Afterwards re-run your .bat launchers, and close any editor that still holds
an old copy of the files in memory.
"""

import pathlib
import sys

# Built by concatenation on purpose: see the self-skip logic in main().
OLD = b"F:" + b"/IBSR_nifti_stripped"
NEW = b"E:" + b"/IBSR_nifti_stripped"

EXTENSIONS = {".py", ".bat", ".cmd", ".md", ".txt", ".json"}


def main():
    if len(sys.argv) > 1:
        root = pathlib.Path(sys.argv[1])
    else:
        root = pathlib.Path(__file__).resolve().parent

    if not root.is_dir():
        sys.exit("[ERROR] not a directory: %s" % root)

    self_path = pathlib.Path(__file__).resolve()

    print("Scanning: %s" % root)
    changed = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in EXTENSIONS:
            continue
        try:
            if p.resolve() == self_path:
                continue
        except OSError:
            pass
        try:
            data = p.read_bytes()
        except OSError:
            continue
        if OLD in data:
            p.write_bytes(data.replace(OLD, NEW))
            changed.append(p)

    if changed:
        print("Patched %d file(s):" % len(changed))
        for p in changed:
            print("   ", p)
    else:
        print("Nothing to do - no file contains the old F: data-root path.")
    print("\nDone. Data root is now %s" % NEW.decode())


if __name__ == "__main__":
    main()
