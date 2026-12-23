
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_PATH = Path("reports/ml_direction_dataset.csv")
MODEL_PATH = Path("reports/logistic_direction_model.joblib")

HORIZON = 5
PURGE_GAP = 10

CLASSES = [-1, 1]
CLASS_NAMES = ["DOWN", "UP"]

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


# ============================================================
# DATA LOADING
# ============================================================

def load_dataset():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)

    required_columns = (
        ["timestamp", "horizon", "future_price_direction"]
        + FEATURES
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing dataset columns: {missing_columns}"
        )

    # Select the requested prediction horizon.
    df = df[df["horizon"] == HORIZON].copy()

    # Remove unchanged observations.
    df = df[
        df["future_price_direction"] != 0
    ].copy()

    # Keep only DOWN (-1) and UP (1).
    df = df[
        df["future_price_direction"].isin(CLASSES)
    ].copy()

    # Clean invalid values.
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)

    df["future_price_direction"] = (
        df["future_price_direction"].astype(int)
    )

    df["timestamp"] = df["timestamp"].astype(int)

    if df.empty:
        raise ValueError(
            f"No observations found for horizon {HORIZON}."
        )

    print("\nDATASET SUMMARY")
    print("=" * 65)
    print(f"Rows: {len(df)}")
    print(f"Unique timestamps: {df['timestamp'].nunique()}")
    print(f"Prediction horizon: {HORIZON}")

    print("\nCLASS DISTRIBUTION")
    print("-" * 65)

    distribution = (
        df["future_price_direction"]
        .value_counts()
        .sort_index()
    )

    for label, count in distribution.items():
        name = "DOWN" if label == -1 else "UP"
        percentage = count / len(df) * 100

        print(
            f"{name:8s}: {count:6d} "
            f"({percentage:.2f}%)"
        )
        # Keep the final market state for each timestamp.
    df = df.sort_values(
    ["timestamp", "event_id"]
    )

    df = df.drop_duplicates(
    subset=["timestamp"],
    keep="last",
    ).copy()

    print("\nAFTER TIMESTAMP DEDUPLICATION")
    print("=" * 65)
    print(f"Rows: {len(df)}")
    print(f"Unique timestamps: {df['timestamp'].nunique()}")

    return df, "future_price_direction"


# ============================================================
# CHRONOLOGICAL SPLIT
# ============================================================

def chronological_split(df, target_column):
    timestamps = np.sort(df["timestamp"].unique())

    n_timestamps = len(timestamps)

    train_end = int(n_timestamps * 0.70)
    validation_end = int(n_timestamps * 0.85)

    train_timestamps = timestamps[:train_end]

    validation_timestamps = timestamps[
        train_end + PURGE_GAP:validation_end
    ]

    test_timestamps = timestamps[
        validation_end + PURGE_GAP:
    ]

    if (
        len(train_timestamps) == 0
        or len(validation_timestamps) == 0
        or len(test_timestamps) == 0
    ):
        raise ValueError(
            "Not enough timestamps for the requested splits."
        )

    train_df = df[
        df["timestamp"].isin(train_timestamps)
    ].copy()

    validation_df = df[
        df["timestamp"].isin(validation_timestamps)
    ].copy()

    test_df = df[
        df["timestamp"].isin(test_timestamps)
    ].copy()

    print("\nCHRONOLOGICAL DATA SPLIT")
    print("=" * 65)

    for name, part in [
        ("Train", train_df),
        ("Validation", validation_df),
        ("Test", test_df),
    ]:
        print(
            f"{name:12s}: {len(part):6d} rows | "
            f"{part['timestamp'].min()} to "
            f"{part['timestamp'].max()}"
        )

    print(f"\nPurge gap: {PURGE_GAP} timestamps")

    return train_df, validation_df, test_df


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

def evaluate_model(model, X, y, dataset_name):
    predictions = model.predict(X)

    probabilities = model.predict_proba(X)

    classifier = model.named_steps["classifier"]

    up_index = list(classifier.classes_).index(1)

    up_probabilities = probabilities[:, up_index]

    print(f"\n{dataset_name.upper()} METRICS")
    print("=" * 65)

    accuracy = accuracy_score(y, predictions)
    balanced_accuracy = balanced_accuracy_score(y, predictions)
    precision = precision_score(
        y, predictions, pos_label=1, zero_division=0
    )
    recall = recall_score(
        y, predictions, pos_label=1, zero_division=0
    )
    f1 = f1_score(
        y, predictions, pos_label=1, zero_division=0
    )

    print(f"Accuracy           : {accuracy:.4f}")
    print(f"Balanced accuracy  : {balanced_accuracy:.4f}")
    print(f"UP precision       : {precision:.4f}")
    print(f"UP recall          : {recall:.4f}")
    print(f"UP F1              : {f1:.4f}")

    if len(np.unique(y)) == 2:
        roc_auc = roc_auc_score(y, up_probabilities)
        avg_precision = average_precision_score(
            (y == 1).astype(int),
            up_probabilities,
        )

        print(f"ROC-AUC            : {roc_auc:.4f}")
        print(f"Average precision  : {avg_precision:.4f}")

    print("\nCLASSIFICATION REPORT")
    print("-" * 65)

    print(
        classification_report(
            y,
            predictions,
            labels=CLASSES,
            target_names=CLASS_NAMES,
            zero_division=0,
        )
    )

    print("CONFUSION MATRIX")
    print("-" * 65)
    print("Rows = Actual | Columns = Predicted")
    print("Order: DOWN, UP")

    print(
        confusion_matrix(
            y,
            predictions,
            labels=CLASSES,
        )
    )

    return predictions


# ============================================================
# BASELINE
# ============================================================

def evaluate_baseline(y, dataset_name):
    majority_class = y.value_counts().idxmax()

    predictions = np.full(
        len(y),
        majority_class,
    )

    print(f"\n{dataset_name.upper()} MAJORITY BASELINE")
    print("=" * 65)

    print(
        "Majority class:",
        "DOWN" if majority_class == -1 else "UP",
    )

    print(
        f"Accuracy: {accuracy_score(y, predictions):.4f}"
    )

    print(
        f"Balanced accuracy: "
        f"{balanced_accuracy_score(y, predictions):.4f}"
    )

    print(
        f"Macro F1: "
        f"{f1_score(y, predictions, average='macro', zero_division=0):.4f}"
    )


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

def print_feature_coefficients(model):
    classifier = model.named_steps["classifier"]

    coefficients = pd.DataFrame(
        {
            "feature": FEATURES,
            "coefficient": classifier.coef_[0],
        }
    )

    coefficients["absolute_importance"] = (
        coefficients["coefficient"].abs()
    )

    coefficients= coefficients.sort_values(
        "absolute_importance",
        ascending=False,
    )

    print("\nFEATURE COEFFICIENTS")
    print("=" * 65)

    print(
        coefficients[
            ["feature", "coefficient"]
        ].to_string(index=False)
    )

    print(
        "\nPositive coefficient: supports UP prediction."
    )
    print(
        "Negative coefficient: supports DOWN prediction."
    )


# ============================================================
# MAIN
# ============================================================

def main():
    df, target_column = load_dataset()

    train_df, validation_df, test_df = (
        chronological_split(df, target_column)
    )

    X_train = train_df[FEATURES]
    y_train = train_df[target_column]

    X_validation = validation_df[FEATURES]
    y_validation = validation_df[target_column]

    X_test = test_df[FEATURES]
    y_test = test_df[target_column]

    # Verify that both classes exist in every split.
    for name, labels in [
        ("Train", y_train),
        ("Validation", y_validation),
        ("Test", y_test),
    ]:
        if set(labels.unique()) != set(CLASSES):
            raise ValueError(
                f"{name} split does not contain both classes. "
                f"Found: {sorted(labels.unique())}"
            )

    print("\nTRAINING CLASS DISTRIBUTION")
    print("=" * 65)
    print(y_train.value_counts().sort_index())

    # Train model.
    model = create_model()

    model.fit(
        X_train,
        y_train,
    )

    # Validation evaluation.
    evaluate_model(
        model,
        X_validation,
        y_validation,
        "Validation",
    )

    evaluate_baseline(
        y_validation,
        "Validation",
    )

    # Final test evaluation.
    evaluate_model(
        model,
        X_test,
        y_test,
        "Test",
    )

    evaluate_baseline(
        y_test,
        "Test",
    )

    # Feature coefficients.
    print_feature_coefficients(model)

    # Save trained model.
    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        {
            "model": model,
            "features": FEATURES,
            "horizon": HORIZON,
            "classes": CLASSES,
        },
        MODEL_PATH,
    )

    print("\nMODEL SAVED")
    print("=" * 65)
    print(MODEL_PATH)


if __name__ == "__main__":
    main()
