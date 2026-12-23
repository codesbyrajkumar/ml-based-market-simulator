
from pathlib import Path

from backtesting.parameter_sweep import (
    run_basic_parameter_sweep,
    rank_parameter_sweep,
)


def main():
    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)

    print("=" * 70)
    print("BASIC MARKET MAKER — PARAMETER OPTIMIZATION")
    print("=" * 70)

    raw_results = run_basic_parameter_sweep(
        steps=1000,
        initial_capital=1_000_000,
    )

    raw_path = reports_dir / "basic_parameter_sweep_raw.csv"
    raw_results.to_csv(raw_path, index=False)

    print("\nRaw experiment results saved:")
    print(raw_path)

    ranked_results = rank_parameter_sweep(raw_results)

    ranked_path = reports_dir / "basic_parameter_sweep_ranked.csv"
    ranked_results.to_csv(ranked_path, index=False)

    print("\nTOP 10 CONFIGURATIONS")
    print("=" * 110)

    print(
        ranked_results.head(10).to_string(
            index=False,
            float_format=lambda value: f"{value:,.4f}",
        )
    )

    print("\nRanked results saved:")
    print(ranked_path)

    print("\nPARAMETER SWEEP COMPLETED")


if __name__ == "__main__":
    main()
