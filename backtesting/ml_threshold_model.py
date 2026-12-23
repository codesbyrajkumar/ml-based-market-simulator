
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
    roc_auc_score,
    average_precision_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DATASET_PATH = Path("reports/ml_threshold_dataset.csv")
MODEL_PATH = Path("reports/logistic_threshold_model.joblib")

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


def load_dataset():
    df = pd.read_csv(DATASET_PATH)

    required = (
        ["timestamp", "threshold_direction"]
        + FEATURES
    )

    missing = [
        col for col in required if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df[required].copy()

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)

    df["timestamp"] = df["timestamp"].astype(int)
    df["threshold_direction"] = (
        df["threshold_direction"].astype(int)
    )

    print("\nDATASET SUMMARY")
    print("=" * 65)
    print(f"Rows: {len(df)}")
    print(
        f"Unique timestamps: {df['timestamp'].nunique()}"
    )

    print("\nCLASS DISTRIBUTION")
    print(
        df["threshold_direction"]
        .value_counts()
        .sort_index()
    )

    return df


def chronological_split(df):
    timestamps = np.sort(df["timestamp"].unique())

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
    print("=" * 65)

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

    print(f"Purge gap: {PURGE_GAP}")

    return train, validation, test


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


def evaluate(model, X, y, name):
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)

    classifier = model.named_steps["classifier"]
    up_index = list(classifier.classes_).index(1)
    up_probabilities = probabilities[:, up_index]

    print(f"\n{name.upper()} RESULTS")
    print("=" * 65)

    print(
        f"Accuracy: "
        f"{accuracy_score(y, predictions):.4f}"
    )

    print(
        f"Balanced accuracy: "
        f"{balanced_accuracy_score(y, predictions):.4f}"
    )

    print(
        f"ROC-AUC: "
        f"{roc_auc_score(y, up_probabilities):.4f}"
    )

    print(
        f"Average precision: "
        f"{average_precision_score((y == 1).astype(int), up_probabilities):.4f}"
    )

    print("\nCLASSIFICATION REPORT")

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
    print(
        confusion_matrix(
            y,
            predictions,
            labels=CLASSES,
        )
    )

    majority_class = y.value_counts().idxmax()
    baseline = np.full(len(y), majority_class)

    print("\nMAJORITY BASELINE")
    print(
        f"Class: {'DOWN' if majority_class == -1 else 'UP'}"
    )
    print(
        f"Accuracy: {accuracy_score(y, baseline):.4f}"
    )
    print(
        f"Balanced accuracy: "
        f"{balanced_accuracy_score(y, baseline):.4f}"
    )


def main():
    df = load_dataset()

    train, validation, test = chronological_split(df)

    X_train = train[FEATURES]
    y_train = train["threshold_direction"]

    X_validation = validation[FEATURES]
    y_validation = validation["threshold_direction"]

    X_test = test[FEATURES]
    y_test = test["threshold_direction"]

    for name, labels in [
        ("Train", y_train),
        ("Validation", y_validation),
        ("Test", y_test),
    ]:
        if set(labels.unique()) != set(CLASSES):
            raise ValueError(
                f"{name} split does not contain both classes."
            )

    print("\nTRAINING CLASS DISTRIBUTION")
    print(y_train.value_counts().sort_index())

    model = create_model()

    model.fit(X_train, y_train)

    evaluate(
        model,
        X_validation,
        y_validation,
        "Validation",
    )

    evaluate(
        model,
        X_test,
        y_test,
        "Test",
    )

    classifier = model.named_steps["classifier"]

    coefficients = pd.DataFrame({
        "feature": FEATURES,
        "coefficient": classifier.coef_[0],
    })

    coefficients["absolute_importance"] = (
        coefficients["coefficient"].abs()
    )

    coefficients = coefficients.sort_values(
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

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        {
            "model": model,
            "features": FEATURES,
            "threshold_ticks": 5,
            "horizon": 5,
        },
        MODEL_PATH,
    )

    print(f"\nMODEL SAVED: {MODEL_PATH}")


if __name__ == "__main__":
    main()
