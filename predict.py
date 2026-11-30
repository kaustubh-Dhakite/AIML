"""
predict.py — ChargeMap AI
Standalone verification script. Loads pickle model files from model/
and runs 5 test predictions using the Decision Tree.

Run after the notebook has been executed top-to-bottom:
    python predict.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from utils import models_exist, predict_new_sample

# ---------------------------------------------------------------------------
# Test cases: (hour, day_of_week, month, charge_count, fast_count,
#              avg_duration, area, description)
# ---------------------------------------------------------------------------
TEST_CASES = [
    (8,  0, 10,  40, 10, 45.0, 1_200_000, "Monday 8 AM — expected peak"),
    (14, 2,  1,  20,  5, 30.0,   900_000, "Wednesday 2 PM — moderate"),
    (23, 5, 12,  10,  2, 15.0,   600_000, "Saturday 11 PM — low demand"),
    (8,  4, 11, 271, 80, 55.0, 1_400_000, "Friday 8 AM — large hub peak"),
    (12, 1,  9,   6,  0, 20.0,   500_000, "Tuesday noon — slow-only small"),
]


def run():
    print("\nChargeMap AI — Prediction Verification")
    print("=" * 70)

    if not models_exist():
        print(
            "\n[ERROR] Model files not found.\n"
            "Run the notebook top to bottom.\n"
            "It will generate model_deployment.json and model/ pickle files\n"
            "in the root folder.\n"
        )
        sys.exit(1)

    print(f"\n{'#':<3} {'Description':<40} {'Status':<12} {'Confidence':>10}")
    print("-" * 70)

    for i, (hour, dow, month, charge_count, fast_count, avg_dur, area, desc) in enumerate(TEST_CASES, 1):
        try:
            is_weekend = 1 if dow >= 5 else 0
            slow_count = max(0, charge_count - fast_count)

            result = predict_new_sample(
                hour         = hour,
                day_of_week  = dow,
                month        = month,
                is_weekend   = is_weekend,
                charge_count = charge_count,
                fast_count   = fast_count,
                slow_count   = slow_count,
                area         = area,
                avg_duration = avg_dur,
            )

            status     = result.get('label', 'Unknown')
            confidence = float(result.get('confidence', 0.0))
            print(f"{i:<3} {desc:<40} {status:<12} {confidence * 100:>9.1f}%")

        except Exception as e:
            print(f"{i:<3} {desc:<40} ERROR: {e}")

    print("\n" + "=" * 70)
    print("All predictions complete.\n")


if __name__ == "__main__":
    run()
