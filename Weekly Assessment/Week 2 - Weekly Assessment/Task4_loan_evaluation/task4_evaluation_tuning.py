"""Task 4 - Evaluation and Tuning for the Loan Prediction project.

Place loan_data.csv beside this file and run:
    pip install -r requirements.txt
    python task4_evaluation_tuning.py

The validation set is used for model comparison, threshold selection and tuning.
The test set is held back until the final evaluation.
"""
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, roc_auc_score,
    mean_absolute_error, mean_squared_error, r2_score,
)
from sklearn.model_selection import (
    train_test_split, GridSearchCV, RandomizedSearchCV, StratifiedKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from scipy.stats import randint, uniform

RANDOM_STATE = 42
CLASS_TARGET = "not.fully.paid"
REG_TARGET = "installment"
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "loan_data.csv"
REPORTS = BASE_DIR / "reports"


def make_preprocessor(numeric_cols, categorical_cols):
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric, numeric_cols),
        ("categorical", categorical, categorical_cols),
    ])


def make_pipeline(estimator, numeric_cols, categorical_cols):
    return Pipeline([
        ("preprocessor", make_preprocessor(numeric_cols, categorical_cols)),
        ("model", estimator),
    ])


def evaluate_classifier(name, model, X_val, y_val):
    pred = model.predict(X_val)
    row = {
        "Model": name,
        "Accuracy": accuracy_score(y_val, pred),
        "Precision": precision_score(y_val, pred, zero_division=0),
        "Recall": recall_score(y_val, pred, zero_division=0),
        "F1": f1_score(y_val, pred, zero_division=0),
    }
    cm = confusion_matrix(y_val, pred, labels=[0, 1])
    print(f"\n{name}")
    print(pd.Series(row).to_string())
    print("Confusion matrix [[TN, FP], [FN, TP]]:")
    print(cm)
    print("Classification report:")
    print(classification_report(y_val, pred, zero_division=0))
    return row, cm


def main():
    REPORTS.mkdir(exist_ok=True)
    if not DATA_PATH.exists():
        raise FileNotFoundError("Put loan_data.csv in the same folder as this script.")
    df = pd.read_csv(DATA_PATH)
    if CLASS_TARGET not in df.columns or REG_TARGET not in df.columns:
        raise ValueError(f"Dataset must contain {CLASS_TARGET!r} and {REG_TARGET!r}.")

    print("=" * 70)
    print("DATASET")
    print("Shape:", df.shape)
    print("Target counts:\n", df[CLASS_TARGET].value_counts().to_string())
    print("Class proportions:\n", df[CLASS_TARGET].value_counts(normalize=True).round(4).to_string())
    print("\nAccuracy can mislead on imbalanced data: predicting the majority class")
    print("can give high accuracy while missing many defaults (class 1). Recall,")
    print("precision, F1 and the confusion matrix show default detection quality.")

    # Classification: stratified 60/20/20 split (train/validation/test).
    X = df.drop(columns=[CLASS_TARGET])
    y = df[CLASS_TARGET].astype(int)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.40, stratify=y, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_STATE
    )
    numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=np.number).columns.tolist()
    print(f"\nSplit sizes: train={len(X_train)}, validation={len(X_val)}, test={len(X_test)}")

    # Baseline classifiers, followed by tuned RF and XGBoost.
    models = {}
    models["Logistic Regression"] = make_pipeline(
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
        numeric_cols, categorical_cols
    )
    models["Decision Tree"] = make_pipeline(
        DecisionTreeClassifier(max_depth=6, min_samples_leaf=10,
                               class_weight="balanced", random_state=RANDOM_STATE),
        numeric_cols, categorical_cols
    )

    print("\n" + "=" * 70)
    print("RANDOM FOREST GRID SEARCH (3 parameters, 3-fold CV)")
    rf_pipe = make_pipeline(
        RandomForestClassifier(class_weight="balanced_subsample", n_jobs=-1,
                               random_state=RANDOM_STATE),
        numeric_cols, categorical_cols
    )
    rf_grid = {
        "model__n_estimators": [200, 350],
        "model__max_depth": [8, None],
        "model__min_samples_leaf": [2, 5],
    }
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    rf_search = GridSearchCV(
        rf_pipe, rf_grid, scoring="f1", cv=cv, n_jobs=-1, refit=True, verbose=1
    )
    rf_search.fit(X_train, y_train)
    print("Random Forest best parameters:", rf_search.best_params_)
    print("Random Forest best CV F1:", round(rf_search.best_score_, 4))
    models["Random Forest (tuned)"] = rf_search.best_estimator_

    print("\n" + "=" * 70)
    print("XGBOOST RANDOMIZED SEARCH (n_iter=15, 3-fold CV)")
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise ImportError("Install xgboost using: pip install xgboost") from exc

    # Fit preprocessing within each CV fold to avoid validation leakage.
    xgb_pipe = make_pipeline(
        XGBClassifier(
            objective="binary:logistic", eval_metric="logloss",
            tree_method="hist", n_jobs=1, random_state=RANDOM_STATE,
            scale_pos_weight=(y_train == 0).sum() / max((y_train == 1).sum(), 1),
        ),
        numeric_cols, categorical_cols
    )
    xgb_params = {
        "model__n_estimators": randint(100, 401),
        "model__max_depth": randint(2, 7),
        "model__learning_rate": uniform(0.02, 0.18),
        "model__subsample": uniform(0.70, 0.30),
        "model__colsample_bytree": uniform(0.70, 0.30),
        "model__min_child_weight": randint(1, 8),
    }
    xgb_search = RandomizedSearchCV(
        xgb_pipe, xgb_params, n_iter=15, scoring="f1", cv=cv,
        random_state=RANDOM_STATE, n_jobs=-1, refit=True, verbose=1
    )
    xgb_search.fit(X_train, y_train)
    print("XGBoost best parameters:", xgb_search.best_params_)
    print("XGBoost best CV F1:", round(xgb_search.best_score_, 4))
    models["XGBoost (tuned)"] = xgb_search.best_estimator_

    # Fit and evaluate logistic/tree; tuned estimators already refit on train.
    for name in ["Logistic Regression", "Decision Tree"]:
        models[name].fit(X_train, y_train)

    print("\n" + "=" * 70)
    print("VALIDATION CLASSIFICATION METRICS")
    metric_rows, confusion_rows = [], []
    for name, model in models.items():
        row, cm = evaluate_classifier(name, model, X_val, y_val)
        metric_rows.append(row)
        confusion_rows.append({
            "Model": name, "TN": int(cm[0, 0]), "FP": int(cm[0, 1]),
            "FN": int(cm[1, 0]), "TP": int(cm[1, 1]),
        })
    metrics_df = pd.DataFrame(metric_rows).sort_values("F1", ascending=False)
    metrics_df.to_csv(REPORTS / "classification_metrics.csv", index=False)
    pd.DataFrame(confusion_rows).to_csv(REPORTS / "confusion_matrices.csv", index=False)
    print("\nValidation comparison:\n", metrics_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # ROC comparison for three classifiers: Logistic Regression, tuned RF, tuned XGBoost.
    roc_names = ["Logistic Regression", "Random Forest (tuned)", "XGBoost (tuned)"]
    plt.figure(figsize=(8, 6))
    auc_rows = []
    for name in roc_names:
        model = models[name]
        scores = model.predict_proba(X_val)[:, 1]
        fpr, tpr, _ = roc_curve(y_val, scores)
        auc = roc_auc_score(y_val, scores)
        auc_rows.append({"Model": name, "ROC_AUC": auc})
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", label="Chance")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate (Recall)")
    plt.title("ROC Curves - Validation Set")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(REPORTS / "roc_curves.png", dpi=160)
    plt.close()
    pd.DataFrame(auc_rows).to_csv(REPORTS / "roc_auc_scores.csv", index=False)
    print("\nROC-AUC scores:\n", pd.DataFrame(auc_rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # Select best classifier by validation F1, then choose highest precision
    # among thresholds that achieve at least 75% validation recall.
    best_name = metrics_df.iloc[0]["Model"]
    best_model = models[best_name]
    val_prob = best_model.predict_proba(X_val)[:, 1]
    threshold_rows = []
    for threshold in np.linspace(0.01, 0.99, 99):
        pred = (val_prob >= threshold).astype(int)
        rec = recall_score(y_val, pred, zero_division=0)
        prec = precision_score(y_val, pred, zero_division=0)
        if rec >= 0.75:
            threshold_rows.append((prec, rec, threshold))
    if not threshold_rows:
        chosen_threshold = 0.5
        threshold_precision = precision_score(y_val, val_prob >= chosen_threshold, zero_division=0)
        threshold_recall = recall_score(y_val, val_prob >= chosen_threshold, zero_division=0)
        warnings.warn("No threshold achieved 75% recall; reporting the 0.50 threshold.")
    else:
        threshold_precision, threshold_recall, chosen_threshold = max(
            threshold_rows, key=lambda item: (item[0], item[1], item[2])
        )
    print(f"\nBest validation classifier: {best_name}")
    print(f"Selected threshold: {chosen_threshold:.2f}")
    print(f"Validation recall at threshold: {threshold_recall:.4f}")
    print(f"Validation precision at threshold: {threshold_precision:.4f}")
    pd.DataFrame([{
        "Best model": best_name, "Threshold": chosen_threshold,
        "Validation recall": threshold_recall,
        "Validation precision": threshold_precision,
    }]).to_csv(REPORTS / "selected_threshold.csv", index=False)

    # Regression: predict installment; compare Ridge with a mean-only baseline.
    # This dataset does not contain loan_amount; installment is the numeric target
    # already used in the preceding project task.
    print("\n" + "=" * 70)
    print("REGRESSION METRICS VS MEAN BASELINE")
    Xr = df.drop(columns=[REG_TARGET, CLASS_TARGET])
    yr = df[REG_TARGET]
    Xr_train, Xr_temp, yr_train, yr_temp = train_test_split(
        Xr, yr, test_size=0.40, random_state=RANDOM_STATE
    )
    Xr_val, Xr_test, yr_val, yr_test = train_test_split(
        Xr_temp, yr_temp, test_size=0.50, random_state=RANDOM_STATE
    )
    r_num = Xr.select_dtypes(include=np.number).columns.tolist()
    r_cat = Xr.select_dtypes(exclude=np.number).columns.tolist()
    reg_model = make_pipeline(Ridge(alpha=10.0), r_num, r_cat)
    mean_model = make_pipeline(DummyRegressor(strategy="mean"), r_num, r_cat)
    reg_model.fit(Xr_train, yr_train)
    mean_model.fit(Xr_train, yr_train)

    def regression_row(label, estimator, features, actual):
        pred = estimator.predict(features)
        return {
            "Model": label,
            "MAE": mean_absolute_error(actual, pred),
            "RMSE": np.sqrt(mean_squared_error(actual, pred)),
            "R2": r2_score(actual, pred),
        }

    reg_rows = [
        regression_row("Ridge Regression", reg_model, Xr_val, yr_val),
        regression_row("Mean baseline", mean_model, Xr_val, yr_val),
    ]
    reg_df = pd.DataFrame(reg_rows)
    reg_df.to_csv(REPORTS / "regression_metrics.csv", index=False)
    print(reg_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # Final test-set evaluation: use the validation-selected classifier and
    # validation-selected threshold exactly once; do not tune on test data.
    print("\n" + "=" * 70)
    print("FINAL TEST-SET EVALUATION (ONE SELECTED CLASSIFIER)")
    test_prob = best_model.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= chosen_threshold).astype(int)
    test_metrics = {
        "Model": best_name,
        "Threshold": chosen_threshold,
        "Accuracy": accuracy_score(y_test, test_pred),
        "Precision": precision_score(y_test, test_pred, zero_division=0),
        "Recall": recall_score(y_test, test_pred, zero_division=0),
        "F1": f1_score(y_test, test_pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_test, test_prob),
    }
    test_cm = confusion_matrix(y_test, test_pred, labels=[0, 1])
    print(pd.Series(test_metrics).to_string())
    print("Test confusion matrix [[TN, FP], [FN, TP]]:\n", test_cm)
    print(classification_report(y_test, test_pred, zero_division=0))
    pd.DataFrame([test_metrics]).to_csv(REPORTS / "final_test_metrics.csv", index=False)
    pd.DataFrame([{
        "TN": int(test_cm[0, 0]), "FP": int(test_cm[0, 1]),
        "FN": int(test_cm[1, 0]), "TP": int(test_cm[1, 1]),
    }]).to_csv(REPORTS / "final_test_confusion_matrix.csv", index=False)

    print("\nAll reports and the ROC plot are saved in:", REPORTS)


if __name__ == "__main__":
    main()
