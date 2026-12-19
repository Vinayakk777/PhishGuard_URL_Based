"""Re-run the notebook's model comparison with the same 80/20 split.

CatBoost is omitted because it is not installed in the documented environment.

Run from anywhere:
    python scripts/compare_models.py

Reads  : phishing.csv
Writes : reports/model_comparison_results.json
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)

df = pd.read_csv(ROOT / "phishing.csv")
FEATS = [c for c in df.columns if c not in ("Index", "class")]
X, y = df[FEATS], df["class"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
y_phish = (y_test == -1).astype(int)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "K-Nearest Neighbors (k=1)": KNeighborsClassifier(n_neighbors=1),
    "Support Vector Machine": GridSearchCV(
        SVC(), {"gamma": [0.1], "kernel": ["rbf", "linear"]}, n_jobs=-1
    ),
    "Naive Bayes": GaussianNB(),
    "Decision Tree (depth=30)": DecisionTreeClassifier(
        max_depth=30, random_state=42
    ),
    "Random Forest (10 trees)": RandomForestClassifier(
        n_estimators=10, random_state=42
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        max_depth=4, learning_rate=0.7, random_state=42
    ),
    "XGBoost": None,
    "MLP": MLPClassifier(random_state=42),
}

try:
    from xgboost import XGBClassifier

    models["XGBoost"] = XGBClassifier(
        random_state=42, eval_metric="logloss", verbosity=0
    )
except Exception as exc:  # xgboost is optional
    print("xgboost import failed:", exc)

rows = []
for name, model in models.items():
    if model is None:
        continue
    started = time.time()
    try:
        if name == "XGBoost":
            ytr = (y_train == -1).astype(int)
            model.fit(X_train, ytr)
            pred_phish = model.predict(X_test).astype(bool)
            score = model.predict_proba(X_test)[:, 1]
            train_score = model.score(X_train, ytr)
        else:
            model.fit(X_train, y_train)
            pred_phish = model.predict(X_test) == -1
            score = (
                model.predict_proba(X_test)[:, 0]
                if hasattr(model, "predict_proba")
                else -model.decision_function(X_test)
            )
            train_score = model.score(X_train, y_train)

        pred = np.where(pred_phish, -1, 1)
        rows.append(
            {
                "model": name,
                "train_accuracy": float(train_score),
                "test_accuracy": float(accuracy_score(y_test, pred)),
                "precision_phish": float(
                    precision_score(y_test, pred, pos_label=-1)
                ),
                "recall_phish": float(
                    recall_score(y_test, pred, pos_label=-1)
                ),
                "f1_phish": float(f1_score(y_test, pred, pos_label=-1)),
                "roc_auc": float(roc_auc_score(y_phish, score)),
                "pr_auc": float(average_precision_score(y_phish, score)),
                "fit_seconds": round(time.time() - started, 2),
            }
        )
        print(rows[-1], flush=True)
    except Exception as exc:
        rows.append(
            {
                "model": name,
                "error": repr(exc),
                "fit_seconds": round(time.time() - started, 2),
            }
        )
        print(rows[-1], flush=True)

with (REPORTS / "model_comparison_results.json").open(
    "w", encoding="utf-8"
) as fh:
    json.dump(rows, fh, indent=2)

print(pd.DataFrame(rows).to_string(index=False))
