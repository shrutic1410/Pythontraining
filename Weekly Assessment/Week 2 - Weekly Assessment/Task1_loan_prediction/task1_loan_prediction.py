"""Task 1: Concepts, Splits and Leakage - Loan Default Prediction.

Run from this folder with:
    python task1_loan_prediction.py

The script expects loan_data.csv beside this file and writes the accuracy
plot to reports/decision_tree_overfitting.png.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Allows saving plots in terminals/headless environments.
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "loan_data.csv"
REPORTS_DIR = BASE_DIR / "reports"
TARGET = "not.fully.paid"
RANDOM_STATE = 42


def make_preprocessor(numeric_features, categorical_features):
    """Build preprocessing that is fitted only inside each training fold."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ]
    )


def main():
    REPORTS_DIR.mkdir(exist_ok=True)

    # 1. Load and inspect the dataset.
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {DATA_PATH.name}. Place it beside this Python script."
        )

    df = pd.read_csv(DATA_PATH)
    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' was not found in the CSV.")

    print("\n========== DATASET OVERVIEW ==========")
    print(f"Shape: {df.shape}")
    print("Columns:", df.columns.tolist())
    print("\nMissing values by column:\n", df.isna().sum())
    print("\nTarget counts:\n", df[TARGET].value_counts().sort_index())
    print("\nTarget proportions:\n", df[TARGET].value_counts(normalize=True).sort_index().round(4))

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    numeric_features = X.select_dtypes(include="number").columns.tolist()
    categorical_features = X.select_dtypes(exclude="number").columns.tolist()

    # 2. Stratified 60/20/20 split. Test data is held aside until final evaluation.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.40,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=y_temp,
    )

    print("\n========== STRATIFIED DATA SPLIT ==========")
    print(f"Train:      {len(X_train):,} rows ({len(X_train) / len(df):.0%})")
    print(f"Validation: {len(X_val):,} rows ({len(X_val) / len(df):.0%})")
    print(f"Test:       {len(X_test):,} rows ({len(X_test) / len(df):.0%})")
    print("Target rates (train / validation / test):")
    print(
        f"{y_train.mean():.4f} / {y_val.mean():.4f} / {y_test.mean():.4f}"
    )

    # 3. Decision Tree depth experiment to demonstrate overfitting.
    depths = [1, 3, 5, 10, None]
    train_scores = []
    validation_scores = []

    print("\n========== DECISION TREE: OVERFITTING ==========")
    for depth in depths:
        tree_pipeline = Pipeline(
            steps=[
                ("preprocessor", make_preprocessor(numeric_features, categorical_features)),
                ("model", DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE)),
            ]
        )
        tree_pipeline.fit(X_train, y_train)
        train_accuracy = accuracy_score(y_train, tree_pipeline.predict(X_train))
        validation_accuracy = accuracy_score(y_val, tree_pipeline.predict(X_val))
        train_scores.append(train_accuracy)
        validation_scores.append(validation_accuracy)
        print(
            f"Depth {str(depth):>4}: train accuracy = {train_accuracy:.4f} | "
            f"validation accuracy = {validation_accuracy:.4f}"
        )

    labels = [str(depth) for depth in depths]
    plt.figure(figsize=(8, 5))
    plt.plot(labels, train_scores, marker="o", label="Training accuracy")
    plt.plot(labels, validation_scores, marker="o", label="Validation accuracy")
    plt.xlabel("Decision Tree max_depth")
    plt.ylabel("Accuracy")
    plt.title("Decision Tree: Training vs Validation Accuracy")
    plt.ylim(0, 1.05)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plot_path = REPORTS_DIR / "decision_tree_overfitting.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"\nOverfitting plot saved to: {plot_path.relative_to(BASE_DIR)}")

    # 4. Five-fold stratified CV for Logistic Regression.
    logistic_pipeline = Pipeline(
        steps=[
            ("preprocessor", make_preprocessor(numeric_features, categorical_features)),
            ("model", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
        ]
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(
        logistic_pipeline, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1
    )

    print("\n========== LOGISTIC REGRESSION: 5-FOLD CV ==========")
    print("Fold accuracies:", [round(score, 4) for score in cv_scores])
    print(f"Mean accuracy: {cv_scores.mean():.4f}")
    print(f"Standard deviation: {cv_scores.std():.4f}")
    print(f"CV: {cv_scores.mean():.3f} +/- {cv_scores.std():.3f}")

    # 5. Leakage demonstration using numeric features and the same split seed.
    # WRONG: fit the scaler using the entire dataset before splitting.
    numeric_X = X[numeric_features].copy()
    X_wrong_scaled = StandardScaler().fit_transform(numeric_X)
    X_wrong_train, X_wrong_test, y_wrong_train, y_wrong_test = train_test_split(
        X_wrong_scaled,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    wrong_model = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
    wrong_model.fit(X_wrong_train, y_wrong_train)
    wrong_test_accuracy = accuracy_score(y_wrong_test, wrong_model.predict(X_wrong_test))

    # CORRECT: split first; fit the scaler on training features only.
    X_raw_train, X_raw_test, y_raw_train, y_raw_test = train_test_split(
        numeric_X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    correct_pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
        ]
    )
    correct_pipeline.fit(X_raw_train, y_raw_train)
    correct_test_accuracy = accuracy_score(
        y_raw_test, correct_pipeline.predict(X_raw_test)
    )

    print("\n========== SCALING LEAKAGE DEMONSTRATION ==========")
    print(f"WRONG: scaler fit before split; test accuracy = {wrong_test_accuracy:.4f}")
    print(f"RIGHT: scaler fit on training data only; test accuracy = {correct_test_accuracy:.4f}")
    print(
        "Note: the two accuracy values may be close. Leakage is a flawed evaluation "
        "procedure even when it does not visibly improve the score."
    )

    # 6. Final test evaluation. Refit on train + validation after model selection.
    X_train_validation = pd.concat([X_train, X_val], axis=0)
    y_train_validation = pd.concat([y_train, y_val], axis=0)
    logistic_pipeline.fit(X_train_validation, y_train_validation)
    y_test_pred = logistic_pipeline.predict(X_test)

    print("\n========== FINAL HELD-OUT TEST RESULTS ==========")
    print(f"Test accuracy: {accuracy_score(y_test, y_test_pred):.4f}")
    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, y_test_pred))
    print("\nClassification report:")
    print(classification_report(y_test, y_test_pred, zero_division=0))

    # 7. Four requested ML problem types.
    print("\n========== FOUR ML PROBLEM TYPES ==========")
    print("Spam detection: Supervised learning (classification).")
    print("Customer segmentation: Unsupervised learning (clustering).")
    print("House price prediction: Supervised learning (regression).")
    print("Anomaly detection: Usually unsupervised learning (outlier detection).")

    print("\n========== TASK 1 COMPLETE ==========")


if __name__ == "__main__":
    main()
