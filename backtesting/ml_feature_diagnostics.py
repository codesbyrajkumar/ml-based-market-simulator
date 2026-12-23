
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    average_precision_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_PATH = Path("reports/ml_direction_dataset.csv")
OUTPUT_DIR = Path("reports")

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

TARGET = "threshold_direction"


# ============================================================
# LOAD AND PREPARE DATA
# ============================================================

def load_dataset():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(DATASET_PATH)

    df = pd.read_csv(DATASET_PATH)

    required = (
        ["event_id", "timestamp", "horizon", "price_change_ticks"]
        + FEATURES
    )

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing dataset columns: {missing}"
        )

    # Isolate the five-tick prediction horizon.
    df = df[
        df["horizon"] == HORIZON
    ].copy()

    # Retain the final event state per timestamp.
    df = (
        df.sort_values(["timestamp", "event_id"])
        .drop_duplicates("timestamp", keep="last")
        .reset_index(drop=True)
    )

    df.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True,
    )

    df.dropna(
        subset=FEATURES + [
            "timestamp",
            "price_change_ticks",
        ],
        inplace=True,
    )

    # Generate threshold labels.
    df[TARGET] = np.select(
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

    # Ignore movements below the threshold.
    df = df[
        df[TARGET] != 0
    ].copy()

    df["timestamp"] = df["timestamp"].astype(int)
    df[TARGET] = df[TARGET].astype(int)

    df.reset_index(drop=True, inplace=True)

    if df.empty:
        raise ValueError("Dataset is empty after preparation.")

    if set(df[TARGET].unique()) != {-1, 1}:
        raise ValueError("Dataset must contain DOWN and UP classes.")

    print("\nDATASET SUMMARY")
    print("=" * 70)
    print(f"Rows: {len(df)}")
    print(f"Unique timestamps: {df['timestamp'].nunique()}")

    print("\nCLASS DISTRIBUTION")
    print(df[TARGET].value_counts().sort_index())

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

    print("\nCHRONOLOGICAL SPLIT")
    print("=" * 70)

    for name, part in [
        ("Train", train),
        ("Validation", validation),
        ("Test", test),
    ]:
        print(
            f"{name:12s}: {len(part):5d} rows | "
            f"{part['timestamp'].min()} to "
            f"{part['timestamp'].max()}"
        )

        if set(part[TARGET].unique()) != {-1, 1}:
            raise ValueError(
                f"{name} does not contain both classes."
            )

    print(f"Purge gap: {PURGE_GAP}")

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

def calculate_metrics(model, X, y):

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)

    classifier = model.named_steps["classifier"]

    up_index = list(
        classifier.classes_
    ).index(1)

    up_probabilities = probabilities[:, up_index]

    return {
        "accuracy": accuracy_score(y, predictions),
        "balanced_accuracy": balanced_accuracy_score(
            y, predictions
        ),
        "roc_auc": roc_auc_score(
            (y == 1).astype(int),
            up_probabilities,
        ),
        "average_precision": average_precision_score(
            (y == 1).astype(int),
            up_probabilities,
        ),
    }


# ============================================================
# 1. CORRELATION ANALYSIS
# ============================================================

def correlation_analysis(train):

    rows = []

    for feature in FEATURES:

        pearson = train[feature].corr(
            train["price_change_ticks"],
            method="pearson",
        )

        spearman = train[feature].corr(
            train["price_change_ticks"],
            method="spearman",
        )

        rows.append({
            "feature": feature,
            "pearson_correlation": pearson,
            "spearman_correlation": spearman,
            "absolute_pearson": abs(pearson),
            "absolute_spearman": abs(spearman),
        })

    result = pd.DataFrame(rows)

    result = result.sort_values(
        "absolute_spearman",
        ascending=False,
    )

    result.to_csv(
        OUTPUT_DIR / "ml_feature_correlations.csv",
        index=False,
    )

    print("\nCORRELATION ANALYSIS")
    print("=" * 70)

    print(
        result[
            [
                "feature",
                "pearson_correlation",
                "spearman_correlation",
            ]
        ].to_string(index=False)
    )

    return result


# ============================================================
# 2. UNIVARIATE FEATURE ANALYSIS
# ============================================================

def univariate_analysis(train, validation):

    rows = []

    y_train = (train[TARGET] == 1).astype(int)
    y_validation = (validation[TARGET] == 1).astype(int)

    for feature in FEATURES:

        model = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=3000,
                        random_state=42,
                    ),
                ),
            ]
        )

        model.fit(
            train[[feature]],
            y_train,
        )

        probabilities = model.predict_proba(
            validation[[feature]]
        )[:, 1]

        predictions = model.predict(
            validation[[feature]]
        )

        rows.append({
            "feature": feature,
            "validation_roc_auc": roc_auc_score(
                y_validation,
                probabilities,
            ),
            "validation_accuracy": accuracy_score(
                y_validation,
                predictions,
            ),
            "validation_balanced_accuracy": (
                balanced_accuracy_score(
                    y_validation,
                    predictions,
                )
            ),
        })

    result = pd.DataFrame(rows)

    result["distance_from_random_auc"] = (
        (result["validation_roc_auc"] - 0.5).abs()
    )

    result = result.sort_values(
        "distance_from_random_auc",
        ascending=False,
    )

    result.to_csv(
        OUTPUT_DIR / "ml_univariate_analysis.csv",
        index=False,
    )

    print("\nUNIVARIATE FEATURE ANALYSIS")
    print("=" * 70)

    print(
        result[
            [
                "feature",
                "validation_roc_auc",
                "validation_accuracy",
                "validation_balanced_accuracy",
            ]
        ].to_string(index=False)
    )

    return result


# ============================================================
# 3. PERMUTATION IMPORTANCE
# ============================================================

def permutation_analysis(
    model,
    X_validation,
    y_validation,
):

    result = permutation_importance(
        model,
        X_validation,
        (y_validation == 1).astype(int),
        scoring="roc_auc",
        n_repeats=20,
        random_state=42,
        n_jobs=1,
    )

    importance = pd.DataFrame({
        "feature": FEATURES,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    })

    importance = importance.sort_values(
        "importance_mean",
        ascending=False,
    )

    importance.to_csv(
        OUTPUT_DIR / "ml_permutation_importance.csv",
        index=False,
    )

    print("\nPERMUTATION IMPORTANCE")
    print("=" * 70)

    print(
        importance.to_string(index=False)
    )

    return importance


# ============================================================
# 4. FEATURE ABLATION
# ============================================================

def ablation_analysis(
    train,
    test,
    full_model_metrics,
):

    y_train = train[TARGET]
    y_test = test[TARGET]

    X_train = train[FEATURES]
    X_test = test[FEATURES]

    rows = []

    rows.append({
        "removed_feature": "NONE",
        **full_model_metrics,
    })

    for removed_feature in FEATURES:

        remaining_features = [
            feature for feature in FEATURES
            if feature != removed_feature
        ]

        model = create_model()

        model.fit(
            X_train[remaining_features],
            y_train,
        )

        metrics = calculate_metrics(
            model,
            X_test[remaining_features],
            y_test,
        )

        rows.append({
            "removed_feature": removed_feature,
            **metrics,
        })

    result = pd.DataFrame(rows)

    baseline_auc = result.loc[
        result["removed_feature"] == "NONE",
        "roc_auc",
    ].iloc[0]

    result["roc_auc_change"] = (
        result["roc_auc"] - baseline_auc
    )

    result = result.sort_values(
        "roc_auc",
        ascending=False,
    )

    result.to_csv(
        OUTPUT_DIR / "ml_feature_ablation.csv",
        index=False,
    )

    print("\nFEATURE ABLATION")
    print("=" * 70)

    print(
        result.to_string(index=False)
    )

    return result


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = load_dataset()

    train, validation, test = chronological_split(df)

    X_train = train[FEATURES]
    y_train = train[TARGET]

    X_validation = validation[FEATURES]
    y_validation = validation[TARGET]

    X_test = test[FEATURES]
    y_test = test[TARGET]

    # Train full model.
    full_model = create_model()

    full_model.fit(
        X_train,
        y_train,
    )

    validation_metrics = calculate_metrics(
        full_model,
        X_validation,
        y_validation,
    )

    test_metrics = calculate_metrics(
        full_model,
        X_test,
        y_test,
    )

    print("\nFULL MODEL BASELINE")
    print("=" * 70)
    print("Validation:", validation_metrics)
    print("Test:", test_metrics)

    # Run diagnostics.
    correlation_analysis(train)

    univariate_analysis(
        train,
        validation,
    )

    permutation_analysis(
        full_model,
        X_validation,
        y_validation,
    )

    ablation_analysis(
        train,
        test,
        test_metrics,
    )

    print("\nDIAGNOSTICS COMPLETE")
    print("=" * 70)

    print("Generated files:")

    for filename in [
        "ml_feature_correlations.csv",
        "ml_univariate_analysis.csv",
        "ml_permutation_importance.csv",
        "ml_feature_ablation.csv",
    ]:
        print(OUTPUT_DIR / filename)


if __name__ == "__main__":
    main()
