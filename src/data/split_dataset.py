"""Validate and summarize an existing split CSV; does not silently recreate splits."""
import argparse
import pandas as pd
from pathlib import Path
from src.utils.config import project_path

def validate_splits(csv_path):
    path = project_path(csv_path)
    df = pd.read_csv(path)
    required = {"image_path", "label", "split"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: {sorted(required)}")
    if df[list(required)].isna().any().any():
        raise ValueError("CSV contains missing values in required columns.")
    counts = df.split.value_counts().to_dict()
    expected = {"train", "validation", "test"}
    if set(df.split.unique()) != expected:
        raise ValueError(f"Expected splits {expected}, found {set(df.split.unique())}")
    duplicates = df.image_path.duplicated().sum()
    if duplicates:
        raise ValueError(f"Found {duplicates} duplicate image paths across splits.")
    return df, counts

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/processed/dataset_splits.csv")
    args = parser.parse_args()
    data, counts = validate_splits(args.csv)
    print(f"Rows: {len(data)} | Classes: {data.label.nunique()} | Splits: {counts}")
