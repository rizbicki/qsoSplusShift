#!/usr/bin/env python3
"""Generate small processed splits for a non-scientific pipeline smoke test."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dr6"
METADATA_PATH = DATA_DIR / "metadata.json"
OUTPUT_NAMES = ("spec_train.csv", "spec_test.csv", "photo_sample.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create synthetic processed DR6-shaped splits for smoke testing. "
            "These are not substitutes for the scientific data."
        )
    )
    parser.add_argument("--n-train", type=int, default=240)
    parser.add_argument("--n-test", type=int, default=80)
    parser.add_argument("--n-photo", type=int, default=240)
    parser.add_argument("--random-state", type=int, default=20260807)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing processed split files.",
    )
    return parser.parse_args()


def make_features(
    rng: np.random.Generator,
    n_rows: int,
    feature_names: list[str],
    sentinel: float,
    shift: float = 0.0,
) -> pd.DataFrame:
    values = rng.normal(size=(n_rows, len(feature_names)))

    for index, name in enumerate(feature_names):
        if name.startswith("err_"):
            values[:, index] = rng.lognormal(mean=-3.2, sigma=0.45, size=n_rows)
        elif name.startswith("mag_psf_") and "." not in name:
            values[:, index] = 20.0 + shift + 1.2 * values[:, index]
        elif ".mag_psf_r" in name:
            values[:, index] = 0.2 * shift + 0.8 * values[:, index]
        elif name in {"W1", "W2", "FUVmag", "NUVmag"}:
            values[:, index] = 19.0 + shift + 1.5 * values[:, index]

    missing = rng.random(values.shape) < 0.04
    values[missing] = sentinel
    return pd.DataFrame(values, columns=feature_names)


def make_spectroscopic(
    rng: np.random.Generator,
    n_rows: int,
    feature_names: list[str],
    sentinel: float,
    prefix: str,
) -> pd.DataFrame:
    frame = make_features(rng, n_rows, feature_names, sentinel)
    usable = frame.replace(sentinel, np.nan)
    r_mag = usable.get("mag_psf_r", pd.Series(20.0, index=frame.index)).fillna(20.0)
    g_color = usable.get(
        "mag_psf_g.mag_psf_r", pd.Series(0.0, index=frame.index)
    ).fillna(0.0)
    z = 1.5 + 0.22 * (r_mag - 20.0) + 0.35 * g_color
    z += rng.normal(scale=0.22, size=n_rows)
    z = np.clip(z, 0.03, 5.0)
    frame.insert(0, "z", z)
    frame.insert(0, "id", [f"SYN-{prefix}-{index:06d}" for index in range(n_rows)])
    return frame


def main() -> None:
    args = parse_args()
    for name, value in (
        ("--n-train", args.n_train),
        ("--n-test", args.n_test),
        ("--n-photo", args.n_photo),
    ):
        if value < 2:
            raise SystemExit(f"{name} must be at least 2")

    outputs = [DATA_DIR / name for name in OUTPUT_NAMES]
    existing = [path for path in outputs if path.exists()]
    if existing and not args.force:
        names = ", ".join(str(path.relative_to(ROOT)) for path in existing)
        raise SystemExit(
            f"Refusing to overwrite existing data files: {names}. "
            "Remove them or pass --force only if they are synthetic."
        )

    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    feature_names = list(metadata["feature_columns"])
    sentinel = float(metadata["missing_sentinel"])
    rng = np.random.default_rng(args.random_state)

    train = make_spectroscopic(
        rng, args.n_train, feature_names, sentinel, prefix="TRAIN"
    )
    test = make_spectroscopic(
        rng, args.n_test, feature_names, sentinel, prefix="TEST"
    )
    photo = make_features(
        rng, args.n_photo, feature_names, sentinel, shift=0.35
    )
    photo.insert(
        0,
        "id",
        [f"SYN-PHOTO-{index:06d}" for index in range(args.n_photo)],
    )

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(outputs[0], index=False)
    test.to_csv(outputs[1], index=False)
    photo.to_csv(outputs[2], index=False)

    print("Wrote explicitly synthetic smoke-test data:")
    for path, frame in zip(outputs, (train, test, photo)):
        print(f"  {path.relative_to(ROOT)}: {len(frame)} rows")
    print("These files are ignored by Git and must not be used as paper data.")


if __name__ == "__main__":
    main()
