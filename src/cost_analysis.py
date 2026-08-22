"""
Produces outputs/cost_curve.png: precision, recall and total expected cost
across the full range of decision thresholds, with the chosen operating
point marked. This is the visual evidence for "honest metrics including
false-positive cost" — a reviewer can see the tradeoff, not just the one
number we picked.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # allow running from repo root

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from train_classifier import (
    DATA_DIR, OUT_DIR, FEATURE_COLS, TARGET_COL,
    COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE, time_based_split,
)
from sklearn.ensemble import HistGradientBoostingClassifier


def main():
    df = pd.read_csv(DATA_DIR / "transactions.csv")
    train_df, test_df = time_based_split(df)
    clf = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.08, max_depth=6,
        class_weight="balanced", random_state=42,
    )
    clf.fit(train_df[FEATURE_COLS], train_df[TARGET_COL])
    scores = clf.predict_proba(test_df[FEATURE_COLS])[:, 1]
    y_test = test_df[TARGET_COL].values

    precisions, recalls, thresholds = precision_recall_curve(y_test, scores)
    precisions, recalls = precisions[:-1], recalls[:-1]

    n_pos = int(y_test.sum())
    costs = []
    for p, r in zip(precisions, recalls):
        tp = r * n_pos
        fn = n_pos - tp
        fp = tp * (1 - p) / p if p > 0 else (len(y_test) - n_pos)
        costs.append(fn * COST_FALSE_NEGATIVE + fp * COST_FALSE_POSITIVE)
    costs = np.array(costs)

    with open(OUT_DIR / "classifier_results.json") as f:
        chosen = json.load(f)
    chosen_t = chosen["chosen_threshold"]
    idx = int(np.argmin(np.abs(thresholds - chosen_t)))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8), sharex=True)

    ax1.plot(thresholds, precisions, label="Precision")
    ax1.plot(thresholds, recalls, label="Recall")
    ax1.axvline(chosen_t, color="gray", linestyle="--", label=f"Chosen threshold ({chosen_t:.2f})")
    ax1.set_ylabel("Score")
    ax1.set_title("Precision / recall vs. decision threshold (held-out test set)")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(thresholds, costs, color="crimson", label="Expected $ cost")
    ax2.axvline(chosen_t, color="gray", linestyle="--")
    ax2.scatter([chosen_t], [costs[idx]], color="black", zorder=5,
                label=f"Chosen: ${costs[idx]:,.0f}")
    ax2.set_xlabel("Decision threshold")
    ax2.set_ylabel("Expected cost (USD)")
    ax2.set_title("Total expected cost vs. threshold (FN cost=$%d, FP cost=$%d)"
                  % (COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE))
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    out_path = OUT_DIR / "cost_curve.png"
    plt.savefig(out_path, dpi=150)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
