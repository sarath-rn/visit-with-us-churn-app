from pathlib import Path
import pandas as pd

DATA_PATH = Path("tourism_project/data/tourism.csv")


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    required_cols = {"ProdTaken"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    print(f"Dataset registered: {DATA_PATH}")
    print(f"Shape: {df.shape}")
    print("Columns:", list(df.columns))
    null_counts = df.isnull().sum()
    non_zero_nulls = null_counts[null_counts > 0]
    print("Null counts (non-zero):", non_zero_nulls.to_dict() if not non_zero_nulls.empty else "None")


if __name__ == "__main__":
    main()
