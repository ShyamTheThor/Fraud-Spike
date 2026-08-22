"""
Generates a synthetic transaction stream shaped like real card-transaction
data (time-ordered, PCA-style anonymized features, amount, merchant id).

This is a STAND-IN for the real dataset. For the actual buildathon submission,
swap this out for the Kaggle "Credit Card Fraud Detection" dataset
(https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) or the IEEE-CIS
Fraud Detection dataset — both have a `Time`/`TransactionDT` column, which is
exactly what the spike detector needs. See README.md "Using real data".

Two kinds of fraud are injected, on purpose:
  1. Organic fraud: scattered, low-rate, individually detectable by a
     per-transaction classifier.
  2. Attack windows: short bursts (card-testing / bot attacks) where one
     merchant sees a spike in small, rapid-fire fraudulent transactions.
     These are the pattern a per-transaction classifier alone tends to miss
     early, because each individual transaction looks only mildly unusual —
     it's the RATE that gives it away. That's the gap the spike detector
     is built to close.

Ground truth for attack windows is saved separately so we can score the
spike detector honestly, the same way we score the classifier.
"""
import numpy as np
import pandas as pd
from pathlib import Path

RNG_SEED = 42
N_DAYS = 14
N_MERCHANTS = 20                # fewer merchants -> enough volume per merchant per window
BASE_TXNS_PER_DAY = 20000
N_FEATURES = 10
ORGANIC_FRAUD_RATE = 0.003
N_ATTACK_WINDOWS = 8

OUT_DIR = Path(__file__).parent
OUT_DIR.mkdir(parents=True, exist_ok=True)


def generate(seed: int = RNG_SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    total_seconds = N_DAYS * 86400
    n_base = BASE_TXNS_PER_DAY * N_DAYS

    # --- base (organic) transactions ---
    time_s = np.sort(rng.uniform(0, total_seconds, n_base))
    merchant_id = rng.integers(0, N_MERCHANTS, n_base)

    is_fraud = rng.random(n_base) < ORGANIC_FRAUD_RATE
    n_fraud = is_fraud.sum()

    # engineered features: legit ~ N(0,1), organic fraud shifted + more spread
    # (separable enough for a classifier to learn, not trivially separable)
    feats = rng.normal(0, 1, size=(n_base, N_FEATURES))
    fraud_shift = rng.normal(2.2, 0.6, size=N_FEATURES)
    feats[is_fraud] += fraud_shift + rng.normal(0, 1.0, size=(n_fraud, N_FEATURES))

    amount = rng.lognormal(mean=3.2, sigma=1.0, size=n_base)
    amount[is_fraud] = rng.lognormal(mean=2.6, sigma=1.3, size=n_fraud)  # fraud skews smaller/varied

    base_df = pd.DataFrame(feats, columns=[f"V{i+1}" for i in range(N_FEATURES)])
    base_df["Time"] = time_s
    base_df["MerchantId"] = merchant_id
    base_df["Amount"] = amount
    base_df["Class"] = is_fraud.astype(int)
    base_df["AttackWindow"] = -1  # not part of an injected attack

    # --- injected attack windows: card-testing style bursts ---
    attack_rows = []
    windows = []
    # Deliberately place half the attack windows in the "training" portion of
    # the timeline and half in the held-out "test" portion (last 30%), so the
    # spike detector's precision/recall can be honestly measured out-of-sample
    # too, the same way the classifier's is.
    for w in range(N_ATTACK_WINDOWS):
        merchant = rng.integers(0, N_MERCHANTS)
        if w % 2 == 0:
            start = rng.uniform(0.05 * total_seconds, 0.60 * total_seconds)
        else:
            start = rng.uniform(0.74 * total_seconds, 0.92 * total_seconds)
        duration = rng.uniform(1800, 3 * 3600)  # 30 min to 3 hours
        end = start + duration
        n_attack_txns = int(rng.integers(150, 600))

        t = np.sort(rng.uniform(start, end, n_attack_txns))
        # attack transactions overlap MORE with legit feature space than
        # organic fraud does (harder to catch one-by-one -> spike detector earns its keep)
        f = rng.normal(0, 1, size=(n_attack_txns, N_FEATURES))
        f += rng.normal(0.45, 0.3, size=N_FEATURES)  # subtle shift: hard to catch one-by-one
        amt = rng.lognormal(mean=2.7, sigma=0.9, size=n_attack_txns)  # small-but-plausible "test" amounts

        block = pd.DataFrame(f, columns=[f"V{i+1}" for i in range(N_FEATURES)])
        block["Time"] = t
        block["MerchantId"] = merchant
        block["Amount"] = amt
        block["Class"] = 1
        block["AttackWindow"] = w
        attack_rows.append(block)
        windows.append({"window_id": w, "merchant_id": int(merchant),
                         "start_s": start, "end_s": end, "n_txns": n_attack_txns})

    attack_df = pd.concat(attack_rows, ignore_index=True)
    full = pd.concat([base_df, attack_df], ignore_index=True).sort_values("Time").reset_index(drop=True)
    windows_df = pd.DataFrame(windows)

    return full, windows_df


if __name__ == "__main__":
    df, windows_df = generate()
    df.to_csv(OUT_DIR / "transactions.csv", index=False)
    windows_df.to_csv(OUT_DIR / "attack_windows_ground_truth.csv", index=False)
    print(f"Wrote {len(df):,} transactions ({df['Class'].mean()*100:.3f}% fraud) "
          f"and {len(windows_df)} injected attack windows to {OUT_DIR}")
