from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = Path("/content/tourism_project")
DATA_PATH = BASE_DIR / "data" / "tourism.csv"
OUT_DIR = BASE_DIR / "model_building"
OUT_DIR.mkdir(parents=True, exist_ok=True)

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

drop_cols = [c for c in ["Unnamed: 0", "CustomerID"] if c in df.columns]
df = df.drop(columns=drop_cols)

for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].astype(str).str.strip()

target_col = "ProdTaken"
if target_col not in df.columns:
    raise KeyError(f"Expected target column '{target_col}', found: {list(df.columns)}")

X = df.drop(columns=[target_col])
y = df[target_col]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y if y.nunique() == 2 else None,
)

X_train.to_csv(OUT_DIR / "Xtrain.csv", index=False)
X_test.to_csv(OUT_DIR / "Xtest.csv", index=False)
y_train.to_csv(OUT_DIR / "ytrain.csv", index=False)
y_test.to_csv(OUT_DIR / "ytest.csv", index=False)

print(f"Loaded {DATA_PATH.name}: {df.shape}")
print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")
print(f"Saved splits to {OUT_DIR}")
