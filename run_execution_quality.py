
from pathlib import Path

import pandas as pd

from backtesting.execution_quality import (
    calculate_execution_quality,
    compare_execution_quality,
)


REQUIRED_COLUMNS = {
    "strategy",
    "mid_price_at_fill",
    "price",
    "quantity",
    "side",
}


def find_execution_dataset(project_root):
    csv_files = list(project_root.rglob("*.csv"))

    print("\nSEARCHING FOR EXECUTION-QUALITY DATASET...")

    for file in csv_files:
        try:
            columns = set(pd.read_csv(file, nrows=0).columns)

            if REQUIRED_COLUMNS.issubset(columns):
                print(f"Found dataset: {file.relative_to(project_root)}")
                return file

        except Exception as error:
            print(f"Skipping {file.name}: {error}")

    return None


def main():
    project_root = Path(__file__).resolve().parent

    csv_path = find_execution_dataset(project_root)

    if csv_path is None:
        print("\nERROR: No compatible execution-quality CSV found.")
        print("\nRequired columns:")
        for column in sorted(REQUIRED_COLUMNS):
            print(f"- {column}")

        print("\nAvailable CSV files:")
        for file in project_root.rglob("*.csv"):
            print(file.relative_to(project_root))

        return

    trades = pd.read_csv(csv_path)

    if trades.empty:
        print("ERROR: Dataset is empty.")
        return

    print("\nDATASET INFORMATION")
    print("-" * 60)
    print(f"File: {csv_path.name}")
    print(f"Total records: {len(trades)}")
    print(f"Strategies: {trades['strategy'].unique().tolist()}")

    # Strategy comparison
    print("\n" + "=" * 60)
    print("STRATEGY EXECUTION QUALITY COMPARISON")
    print("=" * 60)

    comparison = compare_execution_quality(trades)
    print(comparison)

    # Basic strategy
    basic = trades[
        trades["strategy"].astype(str).str.lower() == "basic"
    ]

    print("\n" + "=" * 60)
    print("BASIC MARKET MAKER EXECUTION QUALITY")
    print("=" * 60)

    if not basic.empty:
        print(calculate_execution_quality(basic))
    else:
        print("No Basic strategy records found.")

    # Avellaneda-Stoikov strategy
    as_strategy = trades[
        trades["strategy"].astype(str).str.lower().isin(
            ["avellaneda_stoikov", "avellaneda-stoikov", "as"]
        )
    ]

    print("\n" + "=" * 60)
    print("AVELLANEDA-STOIKOV EXECUTION QUALITY")
    print("=" * 60)

    if not as_strategy.empty:
        print(calculate_execution_quality(as_strategy))
    else:
        print("No Avellaneda-Stoikov records found.")


if __name__ == "__main__":
    main()
