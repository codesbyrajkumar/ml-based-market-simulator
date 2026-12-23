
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

OUTPUT_DIR = Path("reports")

RESULTS_PATH = (
    OUTPUT_DIR / "ml_feature_experiment_results.csv"
)

SUMMARY_PATH = (
    OUTPUT_DIR / "ml_feature_experiment_summary.csv"
)

FEATURE_SETS = {
    "A_all_features": [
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
    ],

    "B_without_momentum_1": [
        "relative_spread",
        "bid_depth_1",
        "ask_depth_1",
        "bid_depth_5",
        "ask_depth_5",
        "depth_imbalance",
        "microprice_deviation",
        "momentum_5",
        "volatility_5",
        "volatility_10",
    ],

    "C_volatility_10_only": [
        "volatility_10",
    ],

    "D_microstructure_volatility": [
        "volatility_10",
        "depth_imbalance",
        "microprice_deviation",
    ],
}


# ============================================================
# DATASET GENERATION
# ============================================================

def generate_dataset(scenario, seed):

    print(
        f"\nGenerating: {scenario} | seed={seed}"
    )

    df = build_ml_dataset(
        scenario=scenario,
        seed=seed,
        steps=STEPS,
        horizons=(HORIZON,),
    )

    required = [
        "timestamp",
        "event_id",
        "price_change_ticks",
    ]

    all_features = sorted({
        feature
        for features in FEATURE_SETS.values()
        for feature in features
    })

    required += all_features

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    df = df[required].copy()

    # One final observation per timestamp.
    df = (
        df.sort_values(["timestamp", "event_id"])
        .drop_duplicates("timestamp", keep="last")
    )

    df.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True,
    )

    df.dropna(inplace=True)

    # Threshold-based target.
    df["target"] = np.select(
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

    df = df[
        df["target"] != 0
    ].copy()

    df["timestamp"] = df["timestamp"].astype(int)
    df["target"] = df["target"].astype(int)

    df.reset_index(drop=True, inplace=True)

    if df.empty:
        raise ValueError("Dataset is empty.")

    return df


# ============================================================
# CHRONOLOGICAL SPLIT
# ============================================================

def chronological_split(df):

    timestamps = np.sort(
        df["timestamp"].unique()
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
# METRICS
# ============================================================

def evaluate(model, X, y):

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
            (y == 1).astype(int),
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
    }


# ============================================================
# SINGLE FEATURE EXPERIMENT
# ============================================================

def run_feature_experiment(
    df,
    feature_name,
    features,
):

    train, validation, test = chronological_split(df)

    for name, part in [
        ("train", train),
        ("validation", validation),
        ("test", test),
    ]:
        if part.empty:
            raise ValueError(
                f"{name} split is empty."
            )

        if set(part["target"].unique()) != {-1, 1}:
            raise ValueError(
                f"{name} split lacks both classes."
            )

    X_train = train[features]
    y_train = train["target"]

    X_validation = validation[features]
    y_validation = validation["target"]

    X_test = test[features]
    y_test = test["target"]

    model = create_model()

    model.fit(
        X_train,
        y_train,
    )

    validation_metrics = evaluate(
        model,
        X_validation,
        y_validation,
    )

    test_metrics = evaluate(
        model,
        X_test,
        y_test,
    )

    return {
        "feature_set": feature_name,
        "feature_count": len(features),
        "train_rows": len(train),
        "validation_rows": len(validation),
        "test_rows": len(test),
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
# AGGREGATED SUMMARY
# ============================================================

def create_summary(results):

    metrics = [
        "validation_roc_auc",
        "validation_balanced_accuracy",
        "test_roc_auc",
        "test_balanced_accuracy",
        "test_accuracy",
        "test_average_precision",
        "test_baseline_accuracy",
    ]

    rows = []

    for feature_set, group in results.groupby("feature_set"):

        row = {
            "feature_set": feature_set,
            "experiments": len(group),
            "feature_count": int(
                group["feature_count"].iloc[0]
            ),
        }

        for metric in metrics:

            row[f"{metric}_mean"] = (
                group[metric].mean()
            )

            row[f"{metric}_std"] = (
                group[metric].std()
            )

        rows.append(row)

    summary = pd.DataFrame(rows)

    return summary.sort_values(
        "validation_roc_auc_mean",
        ascending=False,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = []

    total = (
        len(SCENARIOS)
        * len(SEEDS)
        * len(FEATURE_SETS)
    )

    current = 0

    for scenario in SCENARIOS:

        for seed in SEEDS:

            df = generate_dataset(
                scenario,
                seed,
            )

            for feature_name, features in FEATURE_SETS.items():

                current += 1

                print("\n" + "=" * 70)
                print(
                    f"EXPERIMENT {current}/{total}"
                )
                print(f"Scenario: {scenario}")
                print(f"Seed: {seed}")
                print(f"Feature set: {feature_name}")
                print("=" * 70)

                metrics = run_feature_experiment(
                    df,
                    feature_name,
                    features,
                )

                results.append({
                    "scenario": scenario,
                    "seed": seed,
                    **metrics,
                })

                print(
                    "Validation ROC-AUC:",
                    round(
                        metrics["validation_roc_auc"],
                        4,
                    ),
                )

                print(
                    "Test ROC-AUC:",
                    round(
                        metrics["test_roc_auc"],
                        4,
                    ),
                )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        RESULTS_PATH,
        index=False,
    )

    summary = create_summary(results_df)

    summary.to_csv(
        SUMMARY_PATH,
        index=False,
    )

    print("\n" + "=" * 75)
    print("FEATURE EXPERIMENT RESULTS")
    print("=" * 75)

    print(
        summary.to_string(index=False)
    )

    print("\nFILES SAVED")
    print(RESULTS_PATH)
    print(SUMMARY_PATH)


if __name__ == "__main__":
    main()
