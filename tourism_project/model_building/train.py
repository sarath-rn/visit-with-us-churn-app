import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

# Paths (GitHub Actions downloads the artifact into tourism_project/model_building/)
DATA_DIR = Path("tourism_project/model_building")
DEPLOY_DIR = Path("tourism_project/deployment")
DEPLOY_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load train and test data produced by prep.py / workflow artifact
X_train = pd.read_csv(DATA_DIR / "Xtrain.csv")
X_test = pd.read_csv(DATA_DIR / "Xtest.csv")
y_train = pd.read_csv(DATA_DIR / "ytrain.csv").squeeze()
y_test = pd.read_csv(DATA_DIR / "ytest.csv").squeeze()

# 2. Identify & One-Hot Encode categorical columns
cat_cols = X_train.select_dtypes(include=["object", "category"]).columns.tolist()
num_cols = [c for c in X_train.columns if c not in cat_cols]

encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
if cat_cols:
    X_train_cat = pd.DataFrame(
        encoder.fit_transform(X_train[cat_cols]),
        columns=encoder.get_feature_names_out(cat_cols),
        index=X_train.index,
    )
    X_test_cat = pd.DataFrame(
        encoder.transform(X_test[cat_cols]),
        columns=encoder.get_feature_names_out(cat_cols),
        index=X_test.index,
    )
    X_train_enc = pd.concat([X_train[num_cols].reset_index(drop=True), X_train_cat.reset_index(drop=True)], axis=1)
    X_test_enc = pd.concat([X_test[num_cols].reset_index(drop=True), X_test_cat.reset_index(drop=True)], axis=1)
else:
    X_train_enc = X_train.copy()
    X_test_enc = X_test.copy()

# 3. Define XGBoost model and hyperparameter grid
model = XGBClassifier(
    random_state=42,
    eval_metric="logloss",
    n_jobs=-1,
)

param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [3, 5],
    "learning_rate": [0.05, 0.1],
    "subsample": [0.8, 1.0],
}

# 4. Tune the model
grid_search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    scoring="roc_auc",
    cv=3,
    n_jobs=-1,
    verbose=1,
)
grid_search.fit(X_train_enc, y_train)

best_model = grid_search.best_estimator_

# 5. Log all tuned parameters and CV results
print("\n=== ALL TUNED PARAMETERS & CV SCORES ===")
cv_results = pd.DataFrame(grid_search.cv_results_)[
    ["params", "mean_test_score", "std_test_score", "rank_test_score"]
].sort_values("rank_test_score")
print(cv_results.to_string(index=False))

print("\nBest Parameters:", grid_search.best_params_)
print(f"Best CV ROC-AUC: {grid_search.best_score_:.4f}")

# 6. Evaluate on the test set
y_pred = best_model.predict(X_test_enc)
y_prob = best_model.predict_proba(X_test_enc)[:, 1]

metrics = {
    "best_params": grid_search.best_params_,
    "best_cv_roc_auc": round(float(grid_search.best_score_), 4),
    "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
    "test_precision": round(float(precision_score(y_test, y_pred)), 4),
    "test_recall": round(float(recall_score(y_test, y_pred)), 4),
    "test_f1": round(float(f1_score(y_test, y_pred)), 4),
    "test_roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
    "all_trials": [
        {
            "params": row["params"],
            "mean_cv_roc_auc": round(float(row["mean_test_score"]), 4),
            "rank": int(row["rank_test_score"]),
        }
        for _, row in cv_results.iterrows()
    ],
}

print("\n=== TEST SET EVALUATION ===")
for k in ["test_accuracy", "test_precision", "test_recall", "test_f1", "test_roc_auc"]:
    print(f"{k}: {metrics[k]}")

# 7. Save best model bundle + logged metrics for repository commit
bundle = {
    "model": best_model,
    "encoder": encoder,
    "cat_cols": cat_cols,
}
joblib.dump(bundle, DEPLOY_DIR / "model.joblib")
(DEPLOY_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
print(f"\nSaved model to {DEPLOY_DIR / 'model.joblib'}")
print(f"Saved metrics & tuned params to {DEPLOY_DIR / 'metrics.json'}")
