# Fraud Spike Detector

**Razorpay AI Buildathon — Track 02: AI Risk Manager**
*"Stop the merchant losing money to fraud, returns and chargebacks."*

A two-layer defense system for one specific loss class: **coordinated fraud
bursts** (card-testing / bot attacks) against a merchant, layered on top of
a conventional per-transaction fraud classifier.

- **Layer 1 — classifier**: scores each transaction individually, using a
  cost-optimal decision threshold (not accuracy, not F1 — the threshold
  that minimizes real dollar cost to the merchant).
- **Layer 2 — spike detector**: watches each merchant's traffic over time
  and raises an alert when the *rate* of suspicious transactions jumps
  above that merchant's own recent baseline — catching coordinated attacks
  where each individual transaction looks only mildly unusual, but the
  burst pattern gives it away.

Both layers are scored honestly against a held-out test set, and both
report false-positive cost, not just accuracy.

**Strictly defense-only**: this system flags, scores, and explains. It has
no endpoint or code path that blocks a transaction, retaliates against an
account, or takes any autonomous action — every decision is a "review"
recommendation left to a human or the merchant's own policy layer.

---

## Why a spike detector, not just a classifier

Card-testing attacks are the case a per-transaction classifier structurally
struggles with: an attacker runs dozens of small transactions through
stolen card numbers to find which ones work, and *individually* each
transaction can look close to a normal small purchase. What gives the
attack away is the **rate** — one merchant suddenly seeing 200 transactions
in 30 minutes instead of 10. That's a pattern that only exists at the
aggregate level, which is exactly what Layer 2 is built to catch.

This is demonstrated directly in the results below: injected attack-window
transactions are individually harder for the classifier to catch than
organic fraud, but the spike detector catches the *windows* almost
perfectly by watching the rate instead of individual transactions.

## Architecture

```
                    ┌─────────────────────────┐
  transaction  ───► │  Layer 1: Classifier     │
  (V1..V10,          │  HistGradientBoosting    │───► fraud_score (0-1)
   Amount,            │  cost-optimal threshold  │───► decision: allow / review
   MerchantId,        └─────────────────────────┘
   Time)                          │
                                   ▼
                    ┌─────────────────────────┐
                    │  Layer 2: Spike detector │
                    │  per-merchant time       │───► alert: merchant, window,
                    │  windows, EWMA baseline,  │      z-score, when it started
                    │  z-score change point    │
                    └─────────────────────────┘
                                   │
                                   ▼
                    ┌─────────────────────────┐
                    │  Explanation layer        │───► "Flagged: V6 is 2.1sd
                    │  feature-deviation based   │      above normal; ..."
                    │  (LLM upgrade path noted)  │
                    └─────────────────────────┘
                                   │
                                   ▼
                    FastAPI (/score, /alerts) + static dashboard
```

## Results (held-out test set — last 30% of the timeline, by time, not random)

| Layer | Metric | Value |
|---|---|---|
| Classifier | PR-AUC | 0.316 |
| Classifier | Precision @ chosen threshold | 0.154 |
| Classifier | Recall @ chosen threshold | 0.477 |
| Classifier | False positives per 1,000 flagged | 846 |
| Classifier | Expected cost at threshold | $223,944 |
| Classifier | Cost of doing nothing (baseline) | $321,300 |
| Spike detector | Alert precision | 0.80 |
| Spike detector | Attack windows caught | 4 / 4 (100%) |
| Spike detector | False alarms | 1 |

Full numbers: `outputs/classifier_results.json`, `outputs/spike_detector_results.json`.
Cost tradeoff curve: `outputs/cost_curve.png`.
Spike-detector parameter sweep (not cherry-picked — see the full tradeoff):
`outputs/spike_tuning_sweep.csv`.

**Read this honestly, not as a highlight reel:** the classifier alone is
mediocre (PR-AUC 0.32, precision 15%) on this synthetic data — fraud
detection on held-out, time-ordered data is genuinely hard, and a model
that looks great on a random split is usually lying to you. The spike
detector's near-perfect score is *conditional on the classifier already
running* — it consumes the classifier's (noisy) scores and still finds the
rate signal underneath the noise, which is the actual point being made:
aggregate behavior is a more robust signal than any single transaction for
this loss class.

## The cost framing (why this satisfies "honest metrics including false-positive cost")

The classifier's decision threshold isn't picked to maximize accuracy or
F1. `src/train_classifier.py` sweeps every possible threshold and picks
the one that minimizes:

```
expected_cost = (false_negatives × cost_of_missed_fraud)
              + (false_positives × cost_of_wrongly_holding_a_legit_txn)
```

The two cost constants (`COST_FALSE_NEGATIVE = $180`, `COST_FALSE_POSITIVE
= $12`) are illustrative placeholders standing in for a merchant's real
average chargeback loss and real support/friction cost. **For an actual
merchant, these should come from their own chargeback and support-ticket
data** — swapping them is a one-line change, and `outputs/cost_curve.png`
shows the full tradeoff curve so a reviewer can see exactly what changes at
other thresholds, not just the one number picked.

## Using real data instead of the synthetic stream

`data/generate_synthetic_stream.py` is a stand-in so this repo runs
end-to-end with zero setup. To submit with real data, swap in:

- **[Kaggle: Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)**
  — 284,807 real (anonymized) transactions, `Time`, `V1`-`V28`, `Amount`,
  `Class`. Closest drop-in replacement — rename columns to match
  `FEATURE_COLS` in `src/train_classifier.py`, or adjust `FEATURE_COLS` to
  `V1..V28`.
- **[Kaggle: IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection)**
  — richer, more realistic, has a real `TransactionDT` time column and
  categorical merchant/device features — better if you want to extend the
  spike detector with device/IP fingerprinting for an abuse-ring angle.
- **[PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1)** — synthetic
  but more mechanistically realistic mobile-money transaction simulator,
  good if you want a bigger, noisier stream to stress-test the spike
  detector.

Either way, keep the **time-based split** — a random split on any of these
datasets will leak information and inflate your numbers.

## Running it

```bash
pip install -r requirements.txt --break-system-packages   # or in a venv
python run_pipeline.py
```

This regenerates the synthetic data, trains the classifier, runs the spike
detector, sweeps its parameters, and writes all plots/JSON to `outputs/`.
Everything in the Results table above comes from this one command — run it
yourself, it isn't cherry-picked.

To see the dashboard: `python -m http.server` from the repo root, then
open `http://localhost:8000/app/dashboard.html` (must be served, not
double-clicked, since browsers block local `fetch()` on `file://` URLs).

To run the API: `uvicorn app.api:app --reload --port 8000`, then
`POST /score` with a transaction, or `GET /alerts`.

## What's a placeholder vs. what's real

Being upfront about this, since the buildathon bar rewards honesty over
polish:

- **Real and load-bearing**: the time-based split, the cost-optimal
  threshold search, the spike detector's EWMA/z-score logic, the parameter
  sweep, the FastAPI scoring contract.
- **Synthetic, swap before final submission**: the transaction data itself
  (`data/generate_synthetic_stream.py`) and the two cost constants.
- **Documented but not wired up** (no network/API access in the build
  environment): the LLM-based explanation upgrade in `src/explain.py` —
  the feature-deviation explainer runs today; the Claude API call is a
  ~10-line addition once you have a key locally.

## Next steps with more time

- Replace the feature-deviation explainer with a live LLM call (stub
  already in `src/explain.py`).
- Extend Layer 2 to a lightweight graph layer (shared device/IP/card
  fingerprints across accounts) — a natural bridge toward the "abuse-ring
  sentinel" direction using the IEEE-CIS dataset's richer identity fields.
- Add a rolling backtest (walk the time-based split forward in weekly
  increments) instead of one train/test split, to show the threshold is
  stable over time, not a one-off lucky cut.
