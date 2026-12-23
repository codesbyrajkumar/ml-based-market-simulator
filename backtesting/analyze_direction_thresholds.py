
from pathlib import Path

import pandas as pd


DATASET_PATH = Path("reports/ml_direction_dataset.csv")
HORIZON = 5

THRESHOLDS = [1, 2, 3, 5, 10]


def main():
    df = pd.read_csv(DATASET_PATH)

    df = df[df["horizon"] == HORIZON].copy()

    # Keep the final observation for each timestamp.
    df = df.sort_values(["timestamp", "event_id"])
    df = df.drop_duplicates(
        subset=["timestamp"],
        keep="last",
    )

    changes = df["price_change_ticks"]

    print("\nPRICE MOVEMENT DISTRIBUTION")
    print("=" * 65)

    print(changes.describe(
        percentiles=[0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
    ))

    print("\nTHRESHOLD ANALYSIS")
    print("=" * 85)

    print(
        f"{'Threshold':>10} "
        f"{'DOWN':>10} "
        f"{'UP':>10} "
        f"{'IGNORED':>10} "
        f"{'RETAINED %':>12}"
    )

    for threshold in THRESHOLDS:
        down = (changes <= -threshold).sum()
        up = (changes >= threshold).sum()
        ignored = len(changes) - down - up

        retained_pct = (
            (down + up) / len(changes) * 100
        )

        print(
            f"{threshold:10d} "
            f"{down:10d} "
            f"{up:10d} "
            f"{ignored:10d} "
            f"{retained_pct:11.2f}%"
        )


if __name__ == "__main__":
    main()
