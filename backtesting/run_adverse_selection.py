
import csv
from pathlib import Path

from backtesting.same_event_comparison import compare_same_events
from backtesting.adverse_selection import analyze_adverse_selection


def main():
    print("\nGENERATING SHARED MARKET EVENTS")
    print("=" * 65)

    results = compare_same_events(
        scenario="normal",
        steps=1000,
        seed=42,
    )

    output_dir = Path("reports")
    output_dir.mkdir(exist_ok=True)

    summary_rows = []
    fill_rows = []

    print("\nADVERSE SELECTION ANALYSIS")
    print("=" * 90)

    for strategy_name, backtest_result in results.items():

        analysis = analyze_adverse_selection(
            backtest_result,
            horizons=(1, 5, 10),
        )

        print(f"\nSTRATEGY: {strategy_name.upper()}")
        print("-" * 65)
        print(f"Total fills: {analysis['total_fills']}")

        spread = analysis["spread_capture"]

        print(
            f"Total spread capture: "
            f"{spread['total_capture_value']:.2f}"
        )

        print(
            f"Average spread capture: "
            f"{spread['weighted_average_capture_ticks']:.4f}"
        )

        for horizon, metrics in analysis["markouts"].items():

            print(f"\n{horizon}-STEP MARKOUT")
            print(
                f"Total markout: "
                f"{metrics['total_markout_value']:.2f}"
            )
            print(
                f"Weighted average: "
                f"{metrics['weighted_average_markout_ticks']:.4f}"
            )
            print(
                f"Adverse selection loss: "
                f"{metrics['adverse_selection_loss']:.2f}"
            )
            print(
                f"Favorable markout gain: "
                f"{metrics['favorable_markout_gain']:.2f}"
            )
            print(
                f"Negative fill count: "
                f"{metrics['negative_fill_count']}"
            )
            print(
                f"Negative fill ratio: "
                f"{metrics['negative_fill_ratio']:.2%}"
            )

            summary_rows.append({
                "strategy": strategy_name,
                "scenario": backtest_result["scenario"],
                "seed": backtest_result["seed"],
                "horizon": horizon,
                "total_fills": analysis["total_fills"],
                "spread_capture": spread["total_capture_value"],
                "average_spread_capture": (
                    spread["weighted_average_capture_ticks"]
                ),
                "total_markout": metrics["total_markout_value"],
                "weighted_average_markout": (
                    metrics["weighted_average_markout_ticks"]
                ),
                "adverse_selection_loss": (
                    metrics["adverse_selection_loss"]
                ),
                "favorable_markout_gain": (
                    metrics["favorable_markout_gain"]
                ),
                "negative_fill_count": (
                    metrics["negative_fill_count"]
                ),
                "negative_fill_ratio": (
                    metrics["negative_fill_ratio"]
                ),
            })

            print("\nBUY / SELL BREAKDOWN")

            for side in ("buy", "sell"):
                side_metrics = metrics[side]

                print(
                    f"{side.upper():<6} "
                    f"Fills: {side_metrics['fill_count']:<5} "
                    f"Quantity: {side_metrics['quantity']:<6} "
                    f"Avg markout: "
                    f"{side_metrics['weighted_average_markout_ticks']:.4f}"
                )

        for fill in analysis["fill_details"]:
            row = {
                "strategy": strategy_name,
                "trade_id": fill["trade_id"],
                "timestamp": fill["timestamp"],
                "side": fill["side"],
                "price": fill["price"],
                "quantity": fill["quantity"],
                "mid_price_at_fill": fill["mid_price_at_fill"],
            }

            for horizon in (1, 5, 10):
                markout = fill["markouts"].get(horizon)

                row[f"markout_{horizon}"] = (
                    markout["markout_ticks"]
                    if markout is not None else None
                )

            fill_rows.append(row)

    # Save summary
    summary_path = output_dir / "adverse_selection.csv"

    with summary_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=summary_rows[0].keys(),
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    # Save individual fills
    details_path = output_dir / "adverse_selection_fills.csv"

    with details_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fill_rows[0].keys(),
        )
        writer.writeheader()
        writer.writerows(fill_rows)

    print("\n" + "=" * 65)
    print(f"SUMMARY SAVED: {summary_path}")
    print(f"FILL DETAILS SAVED: {details_path}")


if __name__ == "__main__":
    main()
