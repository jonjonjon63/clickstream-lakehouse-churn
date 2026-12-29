import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

os.makedirs("models", exist_ok=True)

df = pd.read_parquet("data/gold/ml_user_features.parquet")

target = "churned_30d"
cat_cols = ["plan", "country"]
num_cols = [
    "events_60d",
    "events_last_15d",
    "events_prev_45d",
    "purchases_60d",
    "tickets_60d",
    "revenue_60d",
    "active_days_60d",
]

X = df[cat_cols + num_cols]
y = df[target].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

numeric_linear = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])
numeric_tree = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
])

categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

preprocess_linear = ColumnTransformer([
    ("num", numeric_linear, num_cols),
    ("cat", categorical_pipe, cat_cols),
])
preprocess_tree = ColumnTransformer([
    ("num", numeric_tree, num_cols),
    ("cat", categorical_pipe, cat_cols),
])

log_reg = Pipeline([
    ("prep", preprocess_linear),
    ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
])

gb_model = Pipeline([
    ("prep", preprocess_tree),
    (
        "model",
        HistGradientBoostingClassifier(
            max_iter=200,
            class_weight="balanced",
            random_state=42,
        ),
    ),
])

for name, pipe in [("LogisticRegression", log_reg), ("HistGradientBoosting", gb_model)]:
    pipe.fit(X_train, y_train)
    probs = pipe.predict_proba(X_test)[:, 1]
    thresholds = np.linspace(0.1, 0.9, 81)
    f1s = [
        np.sum((probs >= t) & (y_test == 1)) * 2
        / max(np.sum(probs >= t) + np.sum(y_test == 1), 1)
        for t in thresholds
    ]
    best_t = thresholds[int(np.argmax(f1s))]
    tuned_preds = (probs >= best_t).astype(int)
    print(f"Best F1 threshold: {best_t:.2f} (tuned F1: {max(f1s):.3f})")
    print(classification_report(y_test, tuned_preds, digits=3, zero_division=0))
    preds = (probs >= 0.5).astype(int)

    roc = roc_auc_score(y_test, probs) if y_test.nunique() > 1 else np.nan
    pr = average_precision_score(y_test, probs) if y_test.nunique() > 1 else np.nan

    print(f"\n=== {name} ===")
    print(f"ROC-AUC: {roc:.4f} | PR-AUC: {pr:.4f}")
    print(classification_report(y_test, preds, digits=3, zero_division=0))

# Save the gradient boosting pipeline and inspect feature importance
gb_model.fit(X_train, y_train)
joblib.dump(gb_model, "models/churn_model.joblib")

perm = permutation_importance(
    gb_model, X_test, y_test, n_repeats=10, random_state=42, scoring="average_precision"
)
importances = pd.Series(perm.importances_mean, index=X_test.columns).sort_values(ascending=False)

print("\nTop features by permutation PR-AUC importance:")
print(importances.head(6).round(4).to_string())
print("\nSaved model to models/churn_model.joblib")