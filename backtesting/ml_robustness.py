
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    average_precision_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backtesting.ml_dataset import build_ml_dataset


# ============================================================
# CONFIGURATION
# ============================================================

SCENARIOS = [
    "normal",
    "trending",
    "high_volatility",
]

SEEDS = [42, 123, 456, 789, 2026]

STEPS = 5000
HORIZON = 5
THRESHOLD_TICKS = 5
PURGE_GAP = 10

FEATURES = [
    "relative_spread",
    "bid_depth_1",
    "ask_depth_1",
    "bid_depth_5",
    "ask_depth_5",
    "depth_imbalance",
    "microprice_deviation",
    "momentum_1",
    "momentum_5",
    "volatility_5",
    "volatility_10",
]

OUTPUT_DIR = Path("reports")
RESULTS_PATH = OUTPUT_DIR / "ml_robustness_results.csv"
SUMMARY_PATH = OUTPUT_DIR / "ml_robustness_summary.csv"


# ============================================================
# DATASET PREPARATION
# ============================================================

def prepare_dataset(
    scenario: str,
    seed: int,
) -> pd.DataFrame:

    print("\nGenerating market dataset...")
    print(f"Scenario: {scenario}")
    print(f"Seed: {seed}")

    df = build_ml_dataset(
        scenario=scenario,
        seed=seed,
        steps=STEPS,
        horizons=(HORIZON,),
    )

    if df.empty:
        raise ValueError("Generated dataset is empty.")

    required = (
        ["timestamp", "event_id", "price_change_ticks"]
        + FEATURES
    )

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Dataset missing columns: {missing}"
        )

    df = df[required].copy()

    # One observation per timestamp:
    # retain the final event state at that timestamp.
    df = (
        df.sort_values(["timestamp", "event_id"])
        .drop_duplicates("timestamp", keep="last")
        .reset_index(drop=True)
    )

    # Remove invalid feature values.
    df.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True,
    )

    df.dropna(inplace=True)

    # Threshold-based directional labels.
    df["threshold_direction"] = np.select(
        [
            df["price_change_ticks"] >= THRESHOLD_TICKS,
            df["price_change_ticks"] <= -THRESHOLD_TICKS,
        ],
        [
            1,
            -1,
        ],
        default=0,
    )

    # Ignore movements smaller than the threshold.
    df = df[
        df["threshold_direction"] != 0
    ].copy()

    df["timestamp"] = df["timestamp"].astype(int)
    df["threshold_direction"] = (
        df["threshold_direction"].astype(int)
    )

    df.reset_index(drop=True, inplace=True)

    if df.empty:
        raise ValueError(
            f"No threshold observations for {scenario}, seed {seed}"
        )

    print(f"Usable observations: {len(df)}")
    print(f"Unique timestamps: {df['timestamp'].nunique()}")

    print("Class distribution:")
    print(
        df["threshold_direction"]
        .value_counts()
        .sort_index()
        .to_dict()
    )

    return df


# ============================================================
# CHRONOLOGICAL SPLIT
# ============================================================

def chronological_split(
    df: pd.DataFrame,
):
    timestamps = np.sort(
        df["timestamp"].unique()
    )

    if len(timestamps) <= 2 * PURGE_GAP + 10:
        raise ValueError(
            "Insufficient timestamps for chronological split."
        )

    train_end = int(len(timestamps) * 0.70)
    validation_end = int(len(timestamps) * 0.85)

    train_timestamps = timestamps[:train_end]

    validation_timestamps = timestamps[
        train_end + PURGE_GAP:validation_end
    ]

    test_timestamps = timestamps[
        validation_end + PURGE_GAP:
    ]

    train = df[
        df["timestamp"].isin(train_timestamps)
    ].copy()

    validation = df[
        df["timestamp"].isin(validation_timestamps)
    ].copy()

    test = df[
        df["timestamp"].isin(test_timestamps)
    ].copy()

    return train, validation, test


# ============================================================
# MODEL
# ============================================================

def create_model():

    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=3000,
                    class_weight=None,
                    random_state=42,
                ),
            ),
        ]
    )


# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(
    model,
    X,
    y,
):
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)

    classifier = model.named_steps["classifier"]

    up_index = list(
        classifier.classes_
    ).index(1)

    up_probabilities = probabilities[:, up_index]

    majority_class = y.value_counts().idxmax()

    baseline = np.full(
        len(y),
        majority_class,
    )

    return {
        "accuracy": accuracy_score(
            y,
            predictions,
        ),
        "balanced_accuracy": balanced_accuracy_score(
            y,
            predictions,
        ),
        "roc_auc": roc_auc_score(
            y,
            up_probabilities,
        ),
        "average_precision": average_precision_score(
            (y == 1).astype(int),
            up_probabilities,
        ),
        "baseline_accuracy": accuracy_score(
            y,
            baseline,
        ),
        "baseline_balanced_accuracy": (
            balanced_accuracy_score(y, baseline)
        ),
        "test_rows": len(y),
        "up_rate": float((y == 1).mean()),
    }


# ============================================================
# SINGLE EXPERIMENT
# ============================================================

def run_experiment(
    scenario: str,
    seed: int,
) -> dict:

    print("\n" + "=" * 75)
    print(f"EXPERIMENT: {scenario.upper()} | SEED {seed}")
    print("=" * 75)

    df = prepare_dataset(
        scenario=scenario,
        seed=seed,
    )

    train, validation, test = chronological_split(df)

    for name, part in [
        ("Train", train),
        ("Validation", validation),
        ("Test", test),
    ]:
        if part.empty:
            raise ValueError(
                f"{name} split is empty."
            )

        if set(part["threshold_direction"].unique()) != {-1, 1}:
            raise ValueError(
                f"{name} split does not contain both classes."
            )

    print("\nSPLIT SIZES")
    print(f"Train:      {len(train)}")
    print(f"Validation: {len(validation)}")
    print(f"Test:       {len(test)}")

    X_train = train[FEATURES]
    y_train = train["threshold_direction"]

    X_validation = validation[FEATURES]
    y_validation = validation["threshold_direction"]

    X_test = test[FEATURES]
    y_test = test["threshold_direction"]

    model = create_model()

    model.fit(
        X_train,
        y_train,
    )

    validation_metrics = evaluate_model(
        model,
        X_validation,
        y_validation,
    )

    test_metrics = evaluate_model(
        model,
        X_test,
        y_test,
    )

    print("\nVALIDATION")
    print(
        f"Accuracy: {validation_metrics['accuracy']:.4f}"
    )
    print(
        f"Balanced accuracy: "
        f"{validation_metrics['balanced_accuracy']:.4f}"
    )
    print(
        f"ROC-AUC: {validation_metrics['roc_auc']:.4f}"
    )

    print("\nTEST")
    print(
        f"Accuracy: {test_metrics['accuracy']:.4f}"
    )
    print(
        f"Balanced accuracy: "
        f"{test_metrics['balanced_accuracy']:.4f}"
    )
    print(
        f"ROC-AUC: {test_metrics['roc_auc']:.4f}"
    )
    print(
        f"Average precision: "
        f"{test_metrics['average_precision']:.4f}"
    )
    print(
        f"Majority baseline accuracy: "
        f"{test_metrics['baseline_accuracy']:.4f}"
    )

    return {
        "scenario": scenario,
        "seed": seed,
        "dataset_rows": len(df),
        "train_rows": len(train),
        "validation_rows": len(validation),
        **{
            f"validation_{key}": value
            for key, value in validation_metrics.items()
        },
        **{
            f"test_{key}": value
            for key, value in test_metrics.items()
        },
    }


# ============================================================
# ROBUSTNESS SUMMARY
# ============================================================

def create_summary(
    results: pd.DataFrame,
):

    metrics = [
        "test_accuracy",
        "test_balanced_accuracy",
        "test_roc_auc",
        "test_average_precision",
    ]

    summary_rows = []

    for scenario, group in results.groupby("scenario"):

        row = {
            "scenario": scenario,
            "experiments": len(group),
        }

        for metric in metrics:
            row[f"{metric}_mean"] = group[metric].mean()
            row[f"{metric}_std"] = group[metric].std()
            row[f"{metric}_min"] = group[metric].min()
            row[f"{metric}_max"] = group[metric].max()

        row["mean_test_baseline_accuracy"] = (
            group["test_baseline_accuracy"].mean()
        )

        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)

    overall = {
        "scenario": "ALL",
        "experiments": len(results),
    }

    for metric in metrics:
        overall[f"{metric}_mean"] = results[metric].mean()
        overall[f"{metric}_std"] = results[metric].std()
        overall[f"{metric}_min"] = results[metric].min()
        overall[f"{metric}_max"] = results[metric].max()

    overall["mean_test_baseline_accuracy"] = (
        results["test_baseline_accuracy"].mean()
    )

    summary = pd.concat(
        [
            summary,
            pd.DataFrame([overall]),
        ],
        ignore_index=True,
    )

    return summary


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_results = []

    total_experiments = len(SCENARIOS) * len(SEEDS)
    current_experiment = 0

    for scenario in SCENARIOS:

        for seed in SEEDS:

            current_experiment += 1

            print(
                f"\n\nPROGRESS: "
                f"{current_experiment}/{total_experiments}"
            )

            result = run_experiment(
                scenario=scenario,
                seed=seed,
            )

            all_results.append(result)

    results = pd.DataFrame(all_results)

    results.to_csv(
        RESULTS_PATH,
        index=False,
    )

    summary = create_summary(results)

    summary.to_csv(
        SUMMARY_PATH,
        index=False,
    )

    print("\n\n" + "=" * 75)
    print("MULTI-SCENARIO ROBUSTNESS RESULTS")
    print("=" * 75)

    print(
        results[
            [
                "scenario",
                "seed",
                "test_accuracy",
                "test_balanced_accuracy",
                "test_roc_auc",
                "test_average_precision",
                "test_baseline_accuracy",
            ]
        ].to_string(index=False)
    )

    print("\n\nAGGREGATED SUMMARY")
    print("=" * 75)

    print(
        summary.to_string(index=False)
    )

    print("\nFILES SAVED")
    print(RESULTS_PATH)
    print(SUMMARY_PATH)


if __name__ == "__main__":
    main()
