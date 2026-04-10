from __future__ import annotations

import argparse
from pathlib import Path

from src.data import make_patient_level_split, save_splits, scan_dataset


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare patient-level train/val/test CSV splits")
    parser.add_argument("--data-root", type=str, default=".", help="Root containing class folders")
    parser.add_argument("--out-dir", type=str, default="artifacts/splits", help="Output split directory")
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()

    df = scan_dataset(args.data_root)
    splits = make_patient_level_split(
        df,
        val_size=args.val_size,
        test_size=args.test_size,
        seed=args.seed,
    )
    save_splits(splits, args.out_dir)

    out_dir = Path(args.out_dir)
    print(f"Saved splits to: {out_dir.resolve()}")
    for name, frame in splits.items():
        print(f"{name}: {len(frame)} images, patients={frame['patient_id'].nunique()}")


if __name__ == "__main__":
    main()
