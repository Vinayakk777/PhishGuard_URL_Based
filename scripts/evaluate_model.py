"""Reproduce the held-out evaluation of the served model.

Run from anywhere:
    python scripts/evaluate_model.py

Reads  : phishing.csv, model/model.pkl
Writes : reports/evaluation_results.json
"""

from __future__ import annotations

import inspect
import json
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    make_scorer,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)
OUT: dict = {}

# ---------------------------------------------------------------- model
with (ROOT / "model" / "model.pkl").open("rb") as fh:
    model = pickle.load(fh)

# Same compatibility shim as app.py: the pickle was built on sklearn 1.0.1,
# where the loss object was called `loss_`; sklearn >= 1.1 expects `_loss`.
if isinstance(model, GradientBoostingClassifier) and not hasattr(model, "_loss"):
    from sklearn.ensemble._gb_losses import (
        LOSS_FUNCTIONS,
        BinomialDeviance,
        MultinomialDeviance,
    )

    if model.loss in ("deviance", "log_loss"):
        loss_class = (
            MultinomialDeviance if len(model.classes_) > 2 else BinomialDeviance
        )
    else:
        loss_class = LOSS_FUNCTIONS[model.loss]
    if len(inspect.signature(loss_class.__init__).parameters) > 1:
        model._loss = loss_class(model.n_classes_)
    else:
        model._loss = loss_class()

OUT["model"] = {
    "type": type(model).__name__,
    "params": {
        "learning_rate": model.learning_rate,
        "max_depth": model.max_depth,
        "n_estimators": model.n_estimators,
        "subsample": model.subsample,
        "random_state": model.random_state,
        "loss": model.loss,
    },
    "all_params": model.get_params(),
    "classes": model.classes_.tolist(),
    "n_features_in": int(model.n_features_in_),
    "feature_names_in": list(model.feature_names_in_),
}

# ---------------------------------------------------------------- dataset
df = pd.read_csv(ROOT / "phishing.csv")
FEATS = [c for c in df.columns if c not in ("Index", "class")]
X, y = df[FEATS], df["class"]

stats = {
    "rows": int(len(df)),
    "cols": int(df.shape[1]),
    "features": len(FEATS),
    "legit": int((y == 1).sum()),
    "phish": int((y == -1).sum()),
    "legit_pct": float((y == 1).mean() * 100),
    "phish_pct": float((y == -1).mean() * 100),
    "missing": int(df.isna().sum().sum()),
    "unique_vectors": int(df[FEATS].drop_duplicates().shape[0]),
    "exact_duplicate_rows": int(df.duplicated(subset=FEATS + ["class"]).sum()),
    "duplicate_rows_all": int(df.duplicated(subset=FEATS).sum()),
    "unique_with_conflict": int(
        (df.groupby(FEATS, dropna=False)["class"].nunique() > 1).sum()
    ),
    "rows_after_dedup_features_class": int(
        df.drop_duplicates(subset=FEATS + ["class"]).shape[0]
    ),
    "https_zero_rows": int((df["HTTPS"] == 0).sum()),
}
domains: dict[str, int] = {}
for col in FEATS:
    key = ",".join(str(v) for v in sorted(df[col].unique().tolist()))
    domains[key] = domains.get(key, 0) + 1
stats["value_domains"] = domains
OUT["dataset"] = stats

# ------------------------------------------------ notebook's default split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
proba = model.predict_proba(X_test)
p_phish = proba[:, 0]  # classes_ = [-1, 1] -> column 0 is phishing
pred = model.predict(X_test)
y_phish = (y_test == -1).astype(int)

cm = confusion_matrix(y_test, pred, labels=[-1, 1])
phish_correct, phish_missed, legit_blocked, legit_correct = cm.ravel()

eval_main = {
    "train_rows": int(len(X_train)),
    "test_rows": int(len(X_test)),
    "accuracy": float(accuracy_score(y_test, pred)),
    "balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
    "majority_baseline": float((y_test == 1).mean()),
    "precision_phish": float(precision_score(y_test, pred, pos_label=-1)),
    "recall_phish": float(recall_score(y_test, pred, pos_label=-1)),
    "f1_phish": float(f1_score(y_test, pred, pos_label=-1)),
    "precision_legit": float(precision_score(y_test, pred, pos_label=1)),
    "recall_legit": float(recall_score(y_test, pred, pos_label=1)),
    "f1_legit": float(f1_score(y_test, pred, pos_label=1)),
    "f1_macro": float(f1_score(y_test, pred, average="macro")),
    "f1_weighted": float(f1_score(y_test, pred, average="weighted")),
    "roc_auc": float(roc_auc_score(y_phish, p_phish)),
    "pr_auc_phish": float(average_precision_score(y_phish, p_phish)),
    "log_loss": float(log_loss(y_test, proba, labels=[-1, 1])),
    "brier_phish": float(brier_score_loss(y_phish, p_phish)),
    "mcc": float(matthews_corrcoef(y_test, pred)),
    "cohen_kappa": float(cohen_kappa_score(y_test, pred)),
    "confusion_matrix_labels_minus1_1": cm.tolist(),
    "confusion": {
        "actual_phish_pred_phish": int(phish_correct),
        "actual_phish_pred_legit_MISSED": int(phish_missed),
        "actual_legit_pred_phish_BLOCKED": int(legit_blocked),
        "actual_legit_pred_legit": int(legit_correct),
    },
    "test_positive_rate": float(y_phish.mean()),
    "mean_p_phish": float(p_phish.mean()),
    "classification_report": classification_report(
        y_test,
        pred,
        labels=[-1, 1],
        target_names=["phishing", "legitimate"],
        output_dict=True,
        zero_division=0,
    ),
}
OUT["evaluation_default_split"] = eval_main

# --------------------------------------------------- leakage: seen vs unseen
train_vectors = set(map(tuple, X_train.to_numpy().tolist()))
seen = np.array([tuple(row) in train_vectors for row in X_test.to_numpy().tolist()])
OUT["seen_vs_unseen"] = {
    "seen_rows": int(seen.sum()),
    "seen_pct": float(seen.mean() * 100),
    "seen_accuracy": float(accuracy_score(y_test[seen], pred[seen])),
    "unseen_rows": int((~seen).sum()),
    "unseen_accuracy": float(accuracy_score(y_test[~seen], pred[~seen])),
    "seen_roc_auc": float(
        roc_auc_score((y_test[seen] == -1).astype(int), p_phish[seen])
    ),
    "unseen_roc_auc": float(
        roc_auc_score((y_test[~seen] == -1).astype(int), p_phish[~seen])
    ),
}

# ------------------------------------------------------- threshold sweep
sweep = []
for threshold in [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
    flag = p_phish >= threshold
    tp = int((flag & (y_phish == 1)).sum())
    fp = int((flag & (y_phish == 0)).sum())
    fn = int(((~flag) & (y_phish == 1)).sum())
    tn = int(((~flag) & (y_phish == 0)).sum())
    sweep.append(
        {
            "threshold": threshold,
            "precision_phish": tp / (tp + fp) if (tp + fp) else 0.0,
            "recall_phish": tp / (tp + fn) if (tp + fn) else 0.0,
            "f1_phish": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0,
            "false_positive_rate": fp / (fp + tn) if (fp + tn) else 0.0,
            "false_negative_rate": fn / (fn + tp) if (fn + tp) else 0.0,
            "blocked_legit": fp,
            "missed_phish": fn,
        }
    )
OUT["threshold_sweep"] = sweep

# ------------------------------------------------------ feature importance
imp = sorted(
    zip(FEATS, model.feature_importances_.tolist()), key=lambda item: -item[1]
)
OUT["feature_importances"] = imp
OUT["zero_importance_features"] = [name for name, value in imp if value == 0.0]

# -------------------------------------------- deduplicated retrain + 5-fold
dedup = df.drop_duplicates(subset=FEATS + ["class"]).reset_index(drop=True)
Xd, yd = dedup[FEATS], dedup["class"]
Xtr, Xte, ytr, yte = train_test_split(
    Xd, yd, test_size=0.2, random_state=42, stratify=yd
)
fresh = GradientBoostingClassifier(
    max_depth=4, learning_rate=0.7, random_state=42
)
fresh.fit(Xtr, ytr)
pred_d = fresh.predict(Xte)
proba_d = fresh.predict_proba(Xte)
p_phish_d = proba_d[:, 0]
OUT["dedup_retrain"] = {
    "rows_after_dedup": int(len(dedup)),
    "train_rows": int(len(Xtr)),
    "test_rows": int(len(Xte)),
    "train_accuracy": float(accuracy_score(ytr, fresh.predict(Xtr))),
    "test_accuracy": float(accuracy_score(yte, pred_d)),
    "balanced_accuracy": float(balanced_accuracy_score(yte, pred_d)),
    "precision_phish": float(precision_score(yte, pred_d, pos_label=-1)),
    "recall_phish": float(recall_score(yte, pred_d, pos_label=-1)),
    "f1_phish": float(f1_score(yte, pred_d, pos_label=-1)),
    "roc_auc": float(roc_auc_score((yte == -1).astype(int), p_phish_d)),
    "pr_auc_phish": float(
        average_precision_score((yte == -1).astype(int), p_phish_d)
    ),
    "log_loss": float(log_loss(yte, proba_d, labels=[-1, 1])),
    "confusion_matrix": confusion_matrix(yte, pred_d, labels=[-1, 1]).tolist(),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "f1_phish": make_scorer(f1_score, pos_label=-1),
    "precision_phish": make_scorer(precision_score, pos_label=-1),
    "recall_phish": make_scorer(recall_score, pos_label=-1),
}
cv_model = GradientBoostingClassifier(
    max_depth=4, learning_rate=0.7, random_state=42
)
cv_res = cross_validate(cv_model, Xd, yd, cv=cv, scoring=scoring, n_jobs=1)
oof_proba = cross_val_predict(
    cv_model, Xd, yd, cv=cv, method="predict_proba", n_jobs=1
)
oof_phish = oof_proba[:, 0]
OUT["cross_validation_dedup"] = {
    "n_splits": 5,
    "rows": int(len(Xd)),
    "metrics": {
        key.replace("test_", ""): {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "folds": [float(v) for v in values],
        }
        for key, values in cv_res.items()
        if key.startswith("test_")
    }
    | {
        "roc_auc_oof": {
            "mean": float(roc_auc_score((yd == -1).astype(int), oof_phish))
        },
        "pr_auc_oof": {
            "mean": float(
                average_precision_score((yd == -1).astype(int), oof_phish)
            )
        },
    },
    "fit_seconds_mean": float(np.mean(cv_res["fit_time"])),
}

with (REPORTS / "evaluation_results.json").open("w", encoding="utf-8") as fh:
    json.dump(OUT, fh, indent=2, default=float)

print(
    json.dumps(
        {
            "model": OUT["model"]["params"],
            "dataset": OUT["dataset"],
            "default_split": {
                k: v
                for k, v in eval_main.items()
                if k != "classification_report"
            },
            "seen_vs_unseen": OUT["seen_vs_unseen"],
            "dedup_retrain": OUT["dedup_retrain"],
            "cross_validation_dedup": OUT["cross_validation_dedup"],
            "top_importances": imp[:10],
        },
        indent=2,
        default=float,
    )
)
