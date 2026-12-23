
from pathlib import Path

from backtesting.as_parameter_sweep import (
    run_as_parameter_sweep,
    rank_as_parameter_sweep,
)


def main():
    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)

    print("=" * 75)
    print("AVELLANEDA–STOIKOV PARAMETER OPTIMIZATION")
    print("=" * 75)

    raw_results = run_as_parameter_sweep(
        steps=1000,
        initial_capital=1_000_000,
    )

    raw_path = reports_dir / "as_parameter_sweep_raw.csv"
    raw_results.to_csv(raw_path, index=False)

    ranked_results = rank_as_parameter_sweep(raw_results)

    ranked_path = reports_dir / "as_parameter_sweep_ranked.csv"
    ranked_results.to_csv(ranked_path, index=False)

    print("\nTOP 10 CONFIGURATIONS")
    print("=" * 115)

    print(
        ranked_results.head(10).to_string(
            index=False,
            float_format=lambda value: f"{value:,.6f}",
        )
    )

    print("\nSaved:")
    print(raw_path)
    print(ranked_path)

    print("\nAS PARAMETER SWEEP COMPLETED")


if __name__ == "__main__":
    main()
