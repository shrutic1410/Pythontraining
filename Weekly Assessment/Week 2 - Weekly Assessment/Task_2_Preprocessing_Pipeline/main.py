"""
Task 2: Preprocessing, Feature Engineering and ML Pipeline
Dataset: loan_data.csv
Target: not.fully.paid
"""

from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)

warnings.filterwarnings("ignore", category=FutureWarning)

DATA_PATH = Path("loan_data.csv")
MODEL_PATH = Path("loan_pipeline.joblib")
TARGET = "not.fully.paid"
RANDOM_STATE = 42


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Create features using only columns available in the raw input."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        data = X.copy()
        if not isinstance(data, pd.DataFrame):
            data = pd.DataFrame(data)

        # Ordered categories derived from the numeric FICO score.
        if "fico" in data.columns:
            data["fico_band"] = pd.cut(
                pd.to_numeric(data["fico"], errors="coerce"),
                bins=[-np.inf, 639, 699, np.inf],
                labels=["Low", "Medium", "High"],
                ordered=True,
            ).astype("object")

        # Available proxy for the requested income / loan-amount interaction.
        # log.annual.inc is already log income; installment is a payment amount.
        if {"log.annual.inc", "installment"}.issubset(data.columns):
            data["income_installment_interaction"] = (
                pd.to_numeric(data["log.annual.inc"], errors="coerce")
                * pd.to_numeric(data["installment"], errors="coerce")
            )

        # Log transform for a skewed non-negative monetary feature.
        if "revol.bal" in data.columns:
            balance = pd.to_numeric(data["revol.bal"], errors="coerce")
            data["log_revol_bal"] = np.log1p(balance.clip(lower=0))

        # The source has no date column. Use credit-line duration as a
        # meaningful time-related feature instead.
        if "days.with.cr.line" in data.columns:
            data["credit_history_years"] = (
                pd.to_numeric(data["days.with.cr.line"], errors="coerce") / 365.25
            )

        # If a real date column is present in another version of the dataset,
        # decompose it without fabricating dates.
        date_candidates = [
            c for c in data.columns
            if c.lower() in {"application_date", "issue_date", "loan_date", "date"}
        ]
        for col in date_candidates:
            parsed = pd.to_datetime(data[col], errors="coerce")
            data[f"{col}_year"] = parsed.dt.year
            data[f"{col}_month"] = parsed.dt.month
            data[f"{col}_day"] = parsed.dt.day
            data = data.drop(columns=[col])

        return data


def build_preprocessor(numeric_columns, categorical_columns):
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    # fico_band is ordinal; other categorical features are nominal.
    transformers = [
        ("numeric", numeric_pipeline, numeric_columns),
    ]

    nominal_columns = [c for c in categorical_columns if c != "fico_band"]
    if nominal_columns:
        transformers.append((
            "nominal",
            categorical_pipeline,
            nominal_columns,
        ))

    if "fico_band" in categorical_columns:
        ordinal_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ordinal", OrdinalEncoder(
                categories=[["Low", "Medium", "High"]],
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            )),
        ])
        transformers.append(("ordinal", ordinal_pipeline, ["fico_band"]))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )


def build_knn_preprocessor(numeric_columns, categorical_columns):
    # Scaling before KNN makes distances less dominated by large-unit columns.
    numeric_pipeline = Pipeline([
        ("scale_before_knn", StandardScaler()),
        ("imputer", KNNImputer(n_neighbors=5)),
        ("scale_after_knn", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    transformers = [("numeric", numeric_pipeline, numeric_columns)]
    nominal_columns = [c for c in categorical_columns if c != "fico_band"]
    if nominal_columns:
        transformers.append(("nominal", categorical_pipeline, nominal_columns))

    if "fico_band" in categorical_columns:
        ordinal_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ordinal", OrdinalEncoder(
                categories=[["Low", "Medium", "High"]],
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            )),
        ])
        transformers.append(("ordinal", ordinal_pipeline, ["fico_band"]))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "loan_data.csv not found. Put it in the same folder as main.py."
        )

    df = pd.read_csv(DATA_PATH)
    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' is missing from the CSV.")

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    # Determine columns after feature engineering, before model fitting.
    engineered = FeatureEngineer().fit_transform(X)
    categorical_columns = engineered.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()
    numeric_columns = engineered.select_dtypes(
        include=["number", "bool"]
    ).columns.tolist()

    print("Dataset shape:", df.shape)
    print("Original missing values:", int(df.isna().sum().sum()))
    print("Numeric columns:", numeric_columns)
    print("Categorical columns:", categorical_columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    # Main required pipeline: feature engineering + ColumnTransformer + model.
    median_pipeline = Pipeline([
        ("features", FeatureEngineer()),
        ("preprocessor", build_preprocessor(
            numeric_columns, categorical_columns
        )),
        ("classifier", LogisticRegression(max_iter=2000)),
    ])

    median_scores = cross_val_score(
        median_pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
    )
    print("\nSimpleImputer pipeline 5-fold CV accuracies:", median_scores)
    print("Mean CV accuracy: {:.4f}".format(median_scores.mean()))

    # Experiment: KNNImputer on numeric columns, with the same CV folds.
    knn_pipeline = Pipeline([
        ("features", FeatureEngineer()),
        ("preprocessor", build_knn_preprocessor(
            numeric_columns, categorical_columns
        )),
        ("classifier", LogisticRegression(max_iter=2000)),
    ])

    knn_scores = cross_val_score(
        knn_pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
    )
    print("\nKNNImputer pipeline 5-fold CV accuracies:", knn_scores)
    print("Mean KNN CV accuracy: {:.4f}".format(knn_scores.mean()))

    # Fit the required median-imputation pipeline and save the entire pipeline.
    median_pipeline.fit(X_train, y_train)
    test_accuracy = median_pipeline.score(X_test, y_test)
    print("\nTest accuracy: {:.4f}".format(test_accuracy))

    joblib.dump(median_pipeline, MODEL_PATH)
    print(f"Saved fitted pipeline to: {MODEL_PATH}")

    # Load the complete pipeline and predict three untouched raw input rows.
    loaded_pipeline = joblib.load(MODEL_PATH)
    new_raw_rows = X_test.iloc[:3].copy()
    predictions = loaded_pipeline.predict(new_raw_rows)

    print("\nThree raw input rows:")
    print(new_raw_rows.to_string(index=False))
    print("\nPredictions for 3 rows:", predictions.tolist())

    # Save example raw rows and predictions for convenient review.
    output = new_raw_rows.copy()
    output["predicted_not_fully_paid"] = predictions
    output.to_csv("three_row_predictions.csv", index=False)
    print("Saved predictions to: three_row_predictions.csv")


if __name__ == "__main__":
    main()
