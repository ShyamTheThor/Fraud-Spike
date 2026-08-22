"""
Reproduces the entire project end to end, in order:

  1. generate synthetic transaction stream (swap for real Kaggle data — see README)
  2. train the per-transaction classifier, pick a cost-optimal threshold
  3. run the spike detector over the classifier's held-out output
  4. sweep the spike detector's parameters (transparency, not tuning-in-place)
  5. generate the cost curve plot
  6. generate sample flagged-transaction explanations

Run with: python run_pipeline.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent

STEPS = [
    ("Generating synthetic transaction stream", ["data/generate_synthetic_stream.py"]),
    ("Training classifier + cost-optimal threshold", ["src/train_classifier.py"]),
    ("Running spike detector", ["src/spike_detector.py"]),
    ("Sweeping spike detector parameters", ["src/tune_spike_detector.py"]),
    ("Generating cost curve plot", ["src/cost_analysis.py"]),
    ("Generating sample explanations", ["src/explain.py"]),
]


def run(step_name: str, args: list[str]):
    print(f"\n=== {step_name} ===")
    result = subprocess.run([sys.executable] + args, cwd=ROOT)
    if result.returncode != 0:
        print(f"FAILED at: {step_name}")
        sys.exit(result.returncode)


if __name__ == "__main__":
    for name, args in STEPS:
        run(name, args)
    print("\nAll steps complete. See outputs/ for results, app/dashboard.html to view them.")
