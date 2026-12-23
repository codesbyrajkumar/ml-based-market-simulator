
from pathlib import Path

import joblib
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DATASET_PATH = Path("reports/ml_adverse_selection_dataset.csv")
MODEL_PATH = Path("reports/logistic_adverse_selection.joblib")

HORIZON = 5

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
    "side_is_buy",
]


def chronological_split(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split by timestamp, with purging between partitions."""

    timestamps = sorted(df["timestamp"].unique())

    n = len(timestamps)

    train_end = int(n * 0.70)
    validation_end = int(n * 0.85)

    purge_gap = 10

    train_timestamps = timestamps[:train_end]

    validation_timestamps = timestamps[
        train_end + purge_gap:validation_end
    ]

    test_timestamps = timestamps[
        validation_end + purge_gap:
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

    if train.empty or validation.empty or test.empty:
        raise ValueError(
            "One or more chronological splits are empty."
        )

    assert set(train.timestamp).isdisjoint(validation.timestamp)
    assert set(train.timestamp).isdisjoint(test.timestamp)
    assert set(validation.timestamp).isdisjoint(test.timestamp)

    return train, validation, test


def create_model() -> Pipeline:
    """Create a Logistic Regression pipeline."""

    return Pipeline([
        ("scaler", StandardScaler()),
        (
            "classifier",
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=42,
            ),
        ),
    ])


def calculate_metrics(
    y_true,
    y_pred,
    probabilities,
) -> dict:
    """Calculate classification metrics."""

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true,
            y_pred,
            zero_division=0,
        ),
        "recall": recall_score(
            y_true,
            y_pred,
            zero_division=0,
        ),
        "f1": f1_score(
            y_true,
            y_pred,
            zero_division=0,
        ),
        "roc_auc": roc_auc_score(
            y_true,
            probabilities,
        ),
        "pr_auc": average_precision_score(
            y_true,
            probabilities,
        ),
    }


def evaluate_model(
    model,
    X,
    y,
) -> tuple[dict, object, object]:
    """Generate predictions and calculate metrics."""

    probabilities = model.predict_proba(X)[:, 1]

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    metrics = calculate_metrics(
        y,
        predictions,
        probabilities,
    )

    return metrics, predictions, probabilities


def print_metrics(title: str, metrics: dict):
    print(f"\n{title}")
    print("=" * 60)

    for metric, value in metrics.items():
        print(f"{metric:15s}: {value:.4f}")


def main():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(DATASET_PATH)

    # Load dataset.
    df = pd.read_csv(DATASET_PATH)

    # Encode order side.
    df["side_is_buy"] = (
        df["side"] == "BUY"
    ).astype(int)

    # Select prediction horizon.
    df = df[
        df["horizon"] == HORIZON
    ].copy()

    # Remove invalid observations.
    df = df.dropna(
        subset=FEATURES + ["adverse_selection", "timestamp"]
    )

    # Chronological split.
    train, validation, test = chronological_split(df)

    print("\nCHRONOLOGICAL DATA SPLIT")
    print("=" * 60)

    for name, part in [
        ("Train", train),
        ("Validation", validation),
        ("Test", test),
    ]:
        print(
            f"{name}: {len(part)} rows | "
            f"{part.timestamp.min()} to "
            f"{part.timestamp.max()}"
        )

    # Prepare full-model data.
    X_train = train[FEATURES]
    y_train = train["adverse_selection"]

    X_validation = validation[FEATURES]
    y_validation = validation["adverse_selection"]

    X_test = test[FEATURES]
    y_test = test["adverse_selection"]

    # --------------------------------------------------
    # 1. FULL MODEL
    # --------------------------------------------------

    full_model = create_model()

    full_model.fit(
        X_train,
        y_train,
    )

    validation_metrics, _, _ = evaluate_model(
        full_model,
        X_validation,
        y_validation,
    )

    test_metrics, test_predictions, test_probabilities = (
        evaluate_model(
            full_model,
            X_test,
            y_test,
        )
    )

    # --------------------------------------------------
    # 2. SIDE-ONLY BASELINE
    # --------------------------------------------------

    side_features = ["side_is_buy"]

    side_model = create_model()

    side_model.fit(
        train[side_features],
        y_train,
    )

    side_validation_metrics, _, _ = evaluate_model(
        side_model,
        validation[side_features],
        y_validation,
    )

    side_test_metrics, side_predictions, side_probabilities = (
        evaluate_model(
            side_model,
            test[side_features],
            y_test,
        )
    )

    # --------------------------------------------------
    # 3. MAJORITY-CLASS BASELINE
    # --------------------------------------------------

    majority_class = int(
        y_train.mean() >= 0.5
    )

    majority_predictions = [
        majority_class
    ] * len(y_test)

    majority_accuracy = accuracy_score(
        y_test,
        majority_predictions,
    )

    # --------------------------------------------------
    # 4. PRINT RESULTS
    # --------------------------------------------------

    print_metrics(
        "FULL MODEL - VALIDATION METRICS",
        validation_metrics,
    )

    print_metrics(
        "FULL MODEL - TEST METRICS",
        test_metrics,
    )

    print_metrics(
        "SIDE-ONLY MODEL - VALIDATION METRICS",
        side_validation_metrics,
    )

    print_metrics(
        "SIDE-ONLY MODEL - TEST METRICS",
        side_test_metrics,
    )

    print("\nMAJORITY-CLASS BASELINE")
    print("=" * 60)
    print(
        f"Accuracy: {majority_accuracy:.4f}"
    )

    # --------------------------------------------------
    # 5. MODEL COMPARISON
    # --------------------------------------------------

    print("\nMODEL COMPARISON")
    print("=" * 60)

    print(
        f"{'Metric':<18}"
        f"{'Full Model':>15}"
        f"{'Side Only':>15}"
    )

    for metric in test_metrics:
        print(
            f"{metric:<18}"
            f"{test_metrics[metric]:>15.4f}"
            f"{side_test_metrics[metric]:>15.4f}"
        )

    # --------------------------------------------------
    # 6. CONFUSION MATRICES
    # --------------------------------------------------

    print("\nFULL MODEL - TEST CONFUSION MATRIX")
    print("=" * 60)

    print(
        confusion_matrix(
            y_test,
            test_predictions,
        )
    )

    print("\nSIDE-ONLY MODEL - TEST CONFUSION MATRIX")
    print("=" * 60)

    print(
        confusion_matrix(
            y_test,
            side_predictions,
        )
    )
        # --------------------------------------------------
    # 7. SIDE-WISE PREDICTIVE POWER
    # --------------------------------------------------

    print("\nSIDE-WISE TEST PERFORMANCE")
    print("=" * 60)

    test_sides = test["side"].to_numpy()
    test_targets = y_test.to_numpy()

    for side in ["BUY", "SELL"]:

        mask = test_sides == side

        side_targets = test_targets[mask]
        side_probabilities = test_probabilities[mask]

        if len(set(side_targets)) < 2:
            print(f"{side}: Not enough class variation.")
            continue

        side_auc = roc_auc_score(
            side_targets,
            side_probabilities,
        )

        side_accuracy = accuracy_score(
            side_targets,
            (side_probabilities >= 0.5).astype(int),
        )

        print(f"\n{side}")
        print(f"Observations: {mask.sum()}")
        print(f"Positive rate: {side_targets.mean():.4f}")
        print(f"Accuracy: {side_accuracy:.4f}")
        print(f"ROC-AUC: {side_auc:.4f}")





    # --------------------------------------------------
    # 7. FEATURE COEFFICIENTS
    # --------------------------------------------------

    print("\nFULL MODEL COEFFICIENTS")
    print("=" * 60)

    coefficients = (
        full_model
        .named_steps["classifier"]
        .coef_[0]
    )

    importance = pd.DataFrame({
        "feature": FEATURES,
        "coefficient": coefficients,
    })

    importance["absolute_coefficient"] = (
        importance["coefficient"].abs()
    )

    importance = importance.sort_values(
        "absolute_coefficient",
        ascending=False,
    )

    print(
        importance.to_string(
            index=False
        )
    )

    # --------------------------------------------------
    # 8. SAVE FULL MODEL
    # --------------------------------------------------

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        full_model,
        MODEL_PATH,
    )

    print(f"\nSaved full model: {MODEL_PATH}")


if __name__ == "__main__":
    main()
