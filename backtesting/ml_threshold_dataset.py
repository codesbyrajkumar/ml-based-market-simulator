
from pathlib import Path

import pandas as pd


SOURCE_PATH = Path("reports/ml_direction_dataset.csv")
OUTPUT_PATH = Path("reports/ml_threshold_dataset.csv")

HORIZON = 5
THRESHOLD = 5


def main():
    df = pd.read_csv(SOURCE_PATH)

    df = df[df["horizon"] == HORIZON].copy()

    # One observation per timestamp.
    df = df.sort_values(["timestamp", "event_id"])

    df = df.drop_duplicates(
        subset=["timestamp"],
        keep="last",
    )

    # Generate threshold-based target.
    df["threshold_direction"] = 0

    df.loc[
        df["price_change_ticks"] >= THRESHOLD,
        "threshold_direction",
    ] = 1

    df.loc[
        df["price_change_ticks"] <= -THRESHOLD,
        "threshold_direction",
    ] = -1

    # Remove insignificant movements.
    df = df[
        df["threshold_direction"] != 0
    ].copy()

    df["threshold_direction"] = (
        df["threshold_direction"].astype(int)
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print("\nTHRESHOLD DATASET CREATED")
    print("=" * 65)

    print(f"Threshold: {THRESHOLD} ticks")
    print(f"Horizon: {HORIZON}")
    print(f"Rows: {len(df)}")
    print(
        f"Unique timestamps: {df['timestamp'].nunique()}"
    )

    print("\nTARGET DISTRIBUTION")
    print("-" * 65)

    print(
        df["threshold_direction"]
        .value_counts()
        .sort_index()
    )

    print(f"\nSaved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
