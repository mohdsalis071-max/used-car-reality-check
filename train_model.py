"""CLI script to clean the CarDekho dataset and train the fair-price prediction model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from modules.data_loader import DEFAULT_DATASET_PATH, load_and_clean_dataset
from modules.price_predictor import DEFAULT_MODEL_PATH, train_and_save_model


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train the USED-CAR REALITY CHECK RandomForest price estimator."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to 'Car details v3.csv' (default: data/Car details v3.csv).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Output path for the saved Joblib model bundle.",
    )
    args = parser.parse_args()

    try:
        cleaned_df, stats = load_and_clean_dataset(args.data)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        print(
            "Place 'Car details v3.csv' inside the data/ folder or pass --data <path>.",
            file=sys.stderr,
        )
        return 1
    except Exception as exc:
        print(f"ERROR loading dataset: {exc}", file=sys.stderr)
        return 1

    print(
        f"Dataset loaded: {stats['raw_rows']} raw rows -> "
        f"{stats['duplicates_removed']} duplicates removed -> "
        f"{stats['invalid_rows_removed']} invalid rows removed -> "
        f"{stats['final_rows']} clean rows."
    )

    bundle = train_and_save_model(cleaned_df, model_path=args.output)
    metrics = bundle["metrics"]
    print(f"Model saved to: {args.output}")
    print(f"Train size: {metrics['train_size']} | Test size: {metrics['test_size']}")
    print(f"MAE:  INR {metrics['mae']:,.2f}")
    print(f"RMSE: INR {metrics['rmse']:,.2f}")
    print(f"R2:   {metrics['r2']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
