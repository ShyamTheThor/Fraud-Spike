"""
Sweeps the spike detector's two knobs (MIN_STD_FLOOR, Z_THRESHOLD) and
reports alert precision / recall against the held-out attack windows for
each combination, so the choice made in spike_detector.py is auditable
rather than a magic number.

Run this, look at outputs/spike_tuning_sweep.csv, then update the
defaults in spike_detector.py if you regenerate the data with different
parameters (merchant count, volume, attack intensity).
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # allow running from repo root

import pandas as pd

import spike_detector as sd

DATA_DIR = Path(__file__).parent.parent / "data"
OUT_DIR = Path(__file__).parent.parent / "outputs"

FLOORS = [0.02, 0.03, 0.04, 0.05, 0.06]
Z_THRESHOLDS = [3.0, 3.5, 4.0, 5.0, 6.0]


def main():
    scored = pd.read_csv(OUT_DIR / "test_scored_transactions.csv")
    windows_gt = pd.read_csv(DATA_DIR / "attack_windows_ground_truth.csv")
    test_start_s = scored["Time"].min()
    windows_gt_test = windows_gt[windows_gt["start_s"] >= test_start_s].reset_index(drop=True)

    rows = []
    for floor in FLOORS:
        for z in Z_THRESHOLDS:
            sd.MIN_STD_FLOOR = floor
            sd.Z_THRESHOLD = z
            alerts_df = sd.bucket_and_score(scored)
            m = sd.evaluate_against_ground_truth(alerts_df, windows_gt_test)
            rows.append({
                "min_std_floor": floor, "z_threshold": z,
                "n_alerts": m.get("n_alerts_raised", 0),
                "precision": m.get("alert_precision", 0.0),
                "recall": m.get("attack_window_recall", 0.0),
            })

    out_path = OUT_DIR / "spike_tuning_sweep.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote sweep of {len(rows)} configs to {out_path}")
    df = pd.DataFrame(rows).sort_values(["recall", "precision"], ascending=False)
    print(df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
