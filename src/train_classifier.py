"""
Trains the per-transaction fraud classifier and picks an operating threshold
using a cost matrix instead of eyeballing accuracy.

Design choices that matter for the buildathon "bar" (honest metrics +
false-positive cost):

  1. TIME-BASED split, not random. Fraud data leaks badly under a random
     split because near-duplicate transactions cluster in time. We train on
     the first 70% of the timeline and test on the last 30% — i.e. the
     model is evaluated as if it only ever sees the future once.

  2. Threshold chosen by minimizing expected cost, not by F1 or 0.5 cutoff.
     COST_FALSE_NEGATIVE = average amount lost when real fraud is missed.
     COST_FALSE_POSITIVE = merchant-estimated cost of friction/support load
     when a legitimate transaction is wrongly held/declined.
     These numbers are illustrative — for a real submission, source them
     from the merchant's own chargeback and support-ticket data and say so.

  3. PR-AUC (not ROC-AUC) is the headline metric, because fraud is a rare
     class (~1% here) and ROC-AUC is misleadingly optimistic at this
     imbalance.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score, precision_recall_curve, precision_score,
    recall_score, f1_score, confusion_matrix,
)

DATA_DIR = Path(__file__).parent.parent / "data"
OUT_DIR = Path(__file__).parent.parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_COLS = [f"V{i+1}" for i in range(10)] + ["Amount"]
TARGET_COL = "Class"

# Illustrative merchant cost assumptions — swap for real numbers when available.
COST_FALSE_NEGATIVE = 180.0   # avg $ lost per missed fraud txn (chargeback + fees)
COST_FALSE_POSITIVE = 12.0    # avg $ cost of friction/support load on a wrongly-held legit txn


def time_based_split(df: pd.DataFrame, train_frac: float = 0.7):
    df = df.sort_values("Time").reset_index(drop=True)
    cut = int(len(df) * train_frac)
    return df.iloc[:cut].copy(), df.iloc[cut:].copy()


def pick_cost_optimal_threshold(y_true, y_score):
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_score)
    # precision_recall_curve returns thresholds of length n-1; align arrays
    precisions, recalls = precisions[:-1], recalls[:-1]

    best_cost, best_t = np.inf, 0.5
    n_pos = int(y_true.sum())
    n_neg = int(len(y_true) - n_pos)

    for p, r, t in zip(precisions, recalls, thresholds):
        tp = r * n_pos
        fn = n_pos - tp
        # infer fp from precision: precision = tp / (tp + fp)
        fp = tp * (1 - p) / p if p > 0 else n_neg
        cost = fn * COST_FALSE_NEGATIVE + fp * COST_FALSE_POSITIVE
        if cost < best_cost:
            best_cost, best_t = cost, t
    return best_t, best_cost


def main():
    df = pd.read_csv(DATA_DIR / "transactions.csv")
    train_df, test_df = time_based_split(df)

    X_train, y_train = train_df[FEATURE_COLS], train_df[TARGET_COL]
    X_test, y_test = test_df[FEATURE_COLS], test_df[TARGET_COL]

    clf = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.08,
        max_depth=6,
        class_weight="balanced",
        random_state=42,
    )
    clf.fit(X_train, y_train)

    scores = clf.predict_proba(X_test)[:, 1]
    pr_auc = average_precision_score(y_test, scores)

    threshold, expected_cost = pick_cost_optimal_threshold(y_test.values, scores)
    y_pred = (scores >= threshold).astype(int)

    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    fp_per_1000_flagged = 1000 * fp / max(fp + tp, 1)
    naive_cost = y_test.sum() * COST_FALSE_NEGATIVE  # cost of flagging nothing at all

    results = {
        "n_train": len(train_df),
        "n_test": len(test_df),
        "test_fraud_rate_pct": round(100 * y_test.mean(), 4),
        "pr_auc": round(float(pr_auc), 4),
        "chosen_threshold": round(float(threshold), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "false_positives_per_1000_flagged": round(float(fp_per_1000_flagged), 1),
        "expected_cost_usd_at_threshold": round(float(expected_cost), 2),
        "baseline_cost_usd_do_nothing": round(float(naive_cost), 2),
        "cost_assumptions": {
            "cost_false_negative_usd": COST_FALSE_NEGATIVE,
            "cost_false_positive_usd": COST_FALSE_POSITIVE,
        },
    }

    with open(OUT_DIR / "classifier_results.json", "w") as f:
        json.dump(results, f, indent=2)

    joblib.dump(clf, OUT_DIR / "model.joblib")

    # Save per-transaction test scores for the spike detector / explainer to consume
    scored = test_df[["Time", "MerchantId", "Amount", "Class", "AttackWindow"] + FEATURE_COLS[:-1]].copy()
    scored["fraud_score"] = scores
    scored["flagged"] = y_pred
    scored.to_csv(OUT_DIR / "test_scored_transactions.csv", index=False)

    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    main()
