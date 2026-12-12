"""
Fraud detection under class imbalance: a fair comparison.

Dataset: Kaggle "Credit Card Fraud Detection" (ULB), file creditcard.csv
Columns used: V1..V28, Amount (features), Class (label), Time (only to order rows).

What this script does differently from a basic notebook:
  1. Three-way split: train / validation / test.
  2. The decision threshold is tuned on VALIDATION data only, never on test.
  3. Two split styles: "time" (train on the past, test on the future)
     and "random" (stratified), so you can compare them.
  4. Reports PR-AUC (the right metric for rare fraud), plus precision,
     recall, F1 at the tuned threshold, plus raw TP/FP/FN counts.
  5. Repeats everything over several random seeds and reports mean +/- std.
  6. Compares 5 methods: logistic regression, random forest, XGBoost,
     random forest + SMOTE, and Isolation Forest (unsupervised).

Usage:
    python fraud_experiments.py --data creditcard.csv
    python fraud_experiments.py --data creditcard.csv --seeds 2      # quicker first run
    python fraud_experiments.py --data creditcard.csv --splits time
"""

import argparse
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

try:
    from imblearn.over_sampling import SMOTE

    HAS_SMOTE = True
except ImportError:
    HAS_SMOTE = False

ALL_MODELS = ["logreg", "random_forest", "xgboost", "rf_smote", "isolation_forest"]
FEATURES_DROP = ["Class", "Time"]


# ---------------------------------------------------------------- splitting
def time_split(df):
    """Oldest 60% -> train, next 20% -> validation, newest 20% -> test."""
    df = df.sort_values("Time").reset_index(drop=True)
    n = len(df)
    a, b = int(n * 0.6), int(n * 0.8)
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]


def random_split(df, seed):
    """Stratified random 60/20/20 split (keeps the fraud rate equal in each part)."""
    train, temp = train_test_split(
        df, test_size=0.4, stratify=df["Class"], random_state=seed
    )
    val, test = train_test_split(
        temp, test_size=0.5, stratify=temp["Class"], random_state=seed
    )
    return train, val, test


# ------------------------------------------------------------------- models
def fit_and_score(name, X_tr, y_tr, X_va, X_te, seed, n_trees):
    """Train one model, return (validation scores, test scores).
    A higher score always means 'more likely fraud'."""
    if name == "logreg":
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=2000),
        )
        model.fit(X_tr, y_tr)
        return model.predict_proba(X_va)[:, 1], model.predict_proba(X_te)[:, 1]

    if name == "random_forest":
        model = RandomForestClassifier(
            n_estimators=n_trees,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        )
        model.fit(X_tr, y_tr)
        return model.predict_proba(X_va)[:, 1], model.predict_proba(X_te)[:, 1]

    if name == "xgboost":
        pos_weight = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
        model = XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.1,
            scale_pos_weight=pos_weight,
            eval_metric="aucpr",
            n_jobs=-1,
            random_state=seed,
        )
        model.fit(X_tr, y_tr)
        return model.predict_proba(X_va)[:, 1], model.predict_proba(X_te)[:, 1]

    if name == "rf_smote":
        # SMOTE is applied to TRAINING data only. Never to validation/test.
        X_res, y_res = SMOTE(random_state=seed).fit_resample(X_tr, y_tr)
        model = RandomForestClassifier(
            n_estimators=n_trees, n_jobs=-1, random_state=seed
        )
        model.fit(X_res, y_res)
        return model.predict_proba(X_va)[:, 1], model.predict_proba(X_te)[:, 1]

    if name == "isolation_forest":
        # Unsupervised: it never sees the labels. Odd-looking rows score higher.
        model = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1)
        model.fit(X_tr)
        return -model.score_samples(X_va), -model.score_samples(X_te)

    raise ValueError(f"unknown model: {name}")


# ------------------------------------------------------- threshold + metrics
def best_threshold(y_true, scores):
    """Pick the score cut-off that gives the best F1 on the validation set."""
    if y_true.sum() == 0:
        raise ValueError("Validation set has no fraud cases; cannot tune threshold.")
    prec, rec, thr = precision_recall_curve(y_true, scores)
    f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    return thr[np.argmax(f1)]


def evaluate(y_true, scores, threshold):
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "pr_auc": average_precision_score(y_true, scores),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


# ---------------------------------------------------------------- reporting
def to_markdown(summary):
    cols = ["pr_auc", "precision", "recall", "f1"]
    lines = [
        "| split | model | PR-AUC | precision | recall | F1 |",
        "|---|---|---|---|---|---|",
    ]
    for (split, model), row in summary.iterrows():
        cells = [
            f"{row[(c, 'mean')]:.3f} +/- {row[(c, 'std')]:.3f}" for c in cols
        ]
        lines.append(f"| {split} | {model} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="creditcard.csv")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--splits", nargs="+", default=["time", "random"],
                    choices=["time", "random"])
    ap.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS)
    ap.add_argument("--trees", type=int, default=100,
                    help="trees for random forest models (lower = faster)")
    args = ap.parse_args()

    models = list(args.models)
    if "rf_smote" in models and not HAS_SMOTE:
        print("imbalanced-learn not installed; skipping rf_smote "
              "(pip install imbalanced-learn)")
        models.remove("rf_smote")

    df = pd.read_csv(args.data)
    needed = {"Time", "Amount", "Class"}
    if not needed.issubset(df.columns):
        sys.exit(f"CSV must contain columns: {sorted(needed)}")
    feature_cols = [c for c in df.columns if c not in FEATURES_DROP]
    print(f"Loaded {len(df):,} rows, {int(df['Class'].sum())} fraud "
          f"({100 * df['Class'].mean():.3f}%). Features: {len(feature_cols)}")

    rows = []
    for split_name in args.splits:
        for seed in range(args.seeds):
            if split_name == "time":
                train, val, test = time_split(df)
            else:
                train, val, test = random_split(df, seed)

            X_tr, y_tr = train[feature_cols].values, train["Class"].values
            X_va, y_va = val[feature_cols].values, val["Class"].values
            X_te, y_te = test[feature_cols].values, test["Class"].values

            if seed == 0:
                print(f"\n[{split_name} split] fraud cases -> train {y_tr.sum()}, "
                      f"val {y_va.sum()}, test {y_te.sum()}  "
                      f"(few test frauds = noisy recall, say so in your README)")

            for name in models:
                s_va, s_te = fit_and_score(name, X_tr, y_tr, X_va, X_te, seed,
                                           args.trees)
                thr = best_threshold(y_va, s_va)   # tuned on VALIDATION only
                res = evaluate(y_te, s_te, thr)    # reported on TEST
                res.update(split=split_name, model=name, seed=seed)
                rows.append(res)
                print(f"  {split_name:6s} seed {seed} {name:17s} "
                      f"PR-AUC {res['pr_auc']:.3f}  P {res['precision']:.3f}  "
                      f"R {res['recall']:.3f}  F1 {res['f1']:.3f}")

    raw = pd.DataFrame(rows)
    raw.to_csv("results_raw.csv", index=False)

    summary = (raw.groupby(["split", "model"])[["pr_auc", "precision", "recall", "f1"]]
               .agg(["mean", "std"]).fillna(0.0))
    summary.to_csv("results_summary.csv")
    table = to_markdown(summary)
    with open("results_table.md", "w") as f:
        f.write(table + "\n")

    print("\n=== Summary (mean +/- std over seeds, metrics on TEST) ===")
    print(table)
    print("\nSaved: results_raw.csv, results_summary.csv, results_table.md")


if __name__ == "__main__":
    main()
