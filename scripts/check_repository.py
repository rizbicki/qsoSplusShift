#!/usr/bin/env python3
"""Fail if a public repository snapshot contains data or generated artifacts."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent

REQUIRED_FILES = {
    "CITATION.cff",
    "DATA_AVAILABILITY.md",
    "LICENSE",
    "README.md",
    "data/dr6/metadata.json",
    "preprocess_dr6.py",
    "run_experiment_dr6.py",
}

FORBIDDEN_EXACT = {
    "crossmatch_splus_concatenated_quasars_corrected.parquet",
    "match_qso_all_rows_merged.csv",
    "ids_unique.csv",
}

FORBIDDEN_SUFFIXES = {
    ".joblib",
    ".npy",
    ".npz",
    ".parquet",
    ".pkl",
    ".pt",
}


def tracked_files() -> set[str]:
    result = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    return {
        value.decode("utf-8")
        for value in result.stdout.split(b"\0")
        if value
    }


def main() -> int:
    tracked = tracked_files()
    problems: list[str] = []

    missing = sorted(REQUIRED_FILES - tracked)
    if missing:
        problems.append("required files are not tracked: " + ", ".join(missing))

    for name in sorted(tracked):
        path = Path(name)
        if name in FORBIDDEN_EXACT:
            problems.append(f"embargoed input is tracked: {name}")
        if name.startswith("results/"):
            problems.append(f"generated result is tracked: {name}")
        if name.startswith("data/dr6/") and path.suffix.lower() == ".csv":
            problems.append(f"processed object-level data are tracked: {name}")
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            problems.append(f"binary data/model artifact is tracked: {name}")

    if problems:
        print("Repository publication check failed:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1

    print(
        f"Repository publication check passed: {len(tracked)} tracked files, "
        "no embargoed data or generated artifacts detected."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
