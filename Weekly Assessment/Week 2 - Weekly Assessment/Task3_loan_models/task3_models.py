"""Task 3 - Supervised and Unsupervised Models on the LendingClub loan dataset.

Run: python task3_models.py
The script expects loan_data.csv in the same directory.
"""
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             confusion_matrix, silhouette_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "loan_data.csv"
REPORTS = BASE_DIR / "reports"
RANDOM_STATE = 42
CLASS_TARGET = "not.fully.paid"
REG_TARGET = "installment"  # Dataset has no loan_amount column; installment is numeric.


def make_preprocessor(numeric_cols, categorical_cols, scale_numeric=True):
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipe = Pipeline(numeric_steps)
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric_cols),
        ("categorical", categorical_pipe, categorical_cols),
    ])


def main():
    REPORTS.mkdir(exist_ok=True)
    if not DATA_PATH.exists():
        raise FileNotFoundError("Place loan_data.csv beside task3_models.py")
    df = pd.read_csv(DATA_PATH)
    if CLASS_TARGET not in df or REG_TARGET not in df:
        raise ValueError(f"Required columns: {CLASS_TARGET!r} and {REG_TARGET!r}")

    print("\n========== DATASET ==========")
    print(f"Rows, columns: {df.shape}")
    print("Missing values:\n", df.isna().sum().to_string())
    print("\nClassification target counts:\n", df[CLASS_TARGET].value_counts().to_string())

    # ---------------- Supervised classification ----------------
    X = df.drop(columns=[CLASS_TARGET])
    y = df[CLASS_TARGET]
    num_cols = X.select_dtypes(include=np.number).columns.tolist()
    cat_cols = X.select_dtypes(exclude=np.number).columns.tolist()
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=10, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, max_features="sqrt",
            bootstrap=True, oob_score=True, class_weight="balanced_subsample",
            n_jobs=-1, random_state=RANDOM_STATE,
        ),
    }
    fitted = {}
    rows = []
    for name, estimator in models.items():
        pipe = Pipeline([
            ("preprocessor", make_preprocessor(num_cols, cat_cols)),
            ("model", estimator),
        ])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_val)
        fitted[name] = pipe
        rows.append({"Model": name, "Validation accuracy": accuracy_score(y_val, pred),
                     "Validation F1": f1_score(y_val, pred, zero_division=0)})
        print(f"\n{name}: accuracy={rows[-1]['Validation accuracy']:.4f}, F1={rows[-1]['Validation F1']:.4f}")
        if name == "Random Forest":
            print(f"Random Forest OOB score: {pipe.named_steps['model'].oob_score_:.4f}")

    # XGBoost: fit early stopping against the held-out validation set.
    try:
        from xgboost import XGBClassifier
        xgb_prep = make_preprocessor(num_cols, cat_cols)
        xgb_train = xgb_prep.fit_transform(X_train)
        xgb_val = xgb_prep.transform(X_val)
        negative = int((y_train == 0).sum())
        positive = int((y_train == 1).sum())
        xgb_model = XGBClassifier(
            n_estimators=2000, max_depth=4, learning_rate=0.04,
            subsample=0.85, colsample_bytree=0.85,
            objective="binary:logistic", eval_metric="logloss",
            scale_pos_weight=negative / max(positive, 1),
            random_state=RANDOM_STATE, n_jobs=-1,
        )
        # XGBoost 2.x accepts early_stopping_rounds in the constructor;
        # XGBoost 1.x accepts it in fit(). Try both supported APIs.
        try:
            xgb_model.set_params(early_stopping_rounds=30)
            xgb_model.fit(xgb_train, y_train, eval_set=[(xgb_val, y_val)], verbose=False)
        except TypeError:
            xgb_model.fit(xgb_train, y_train, eval_set=[(xgb_val, y_val)],
                          early_stopping_rounds=30, verbose=False)
        xgb_pred = xgb_model.predict(xgb_val)
        rows.append({"Model": "XGBoost (early stopping)",
                     "Validation accuracy": accuracy_score(y_val, xgb_pred),
                     "Validation F1": f1_score(y_val, xgb_pred, zero_division=0)})
        # Keep the preprocessing + fitted estimator together as a pipeline.
        xgb_pipe = Pipeline([("preprocessor", xgb_prep), ("model", xgb_model)])
        fitted["XGBoost"] = xgb_pipe
        print(f"\nXGBoost: accuracy={rows[-1]['Validation accuracy']:.4f}, "
              f"F1={rows[-1]['Validation F1']:.4f}; best_iteration="
              f"{getattr(xgb_model, 'best_iteration', 'not exposed')}")
    except ImportError:
        warnings.warn("xgboost is not installed; install requirements.txt to run XGBoost.")
    except Exception as exc:
        warnings.warn(f"XGBoost could not be trained in this environment: {exc}")

    results = pd.DataFrame(rows).sort_values("Validation F1", ascending=False)
    print("\n========== VALIDATION RESULTS ==========")
    print(results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    results.to_csv(REPORTS / "classification_results.csv", index=False)

    # Logistic predict_proba vs predict for the first five validation rows.
    log_pipe = fitted["Logistic Regression"]
    first_five = X_val.iloc[:5]
    comparison = pd.DataFrame({
        "Actual": y_val.iloc[:5].to_numpy(),
        "Predicted_class": log_pipe.predict(first_five),
        "Probability_class_0": log_pipe.predict_proba(first_five)[:, 0],
        "Probability_class_1": log_pipe.predict_proba(first_five)[:, 1],
    }, index=first_five.index)
    print("\n========== LOGISTIC: predict_proba() vs predict() ==========")
    print(comparison.to_string(float_format=lambda x: f"{x:.4f}"))
    comparison.to_csv(REPORTS / "logistic_first_five_predictions.csv", index_label="row_index")

    # Top five feature importances from Random Forest and XGBoost.
    for key in ["Random Forest", "XGBoost"]:
        if key not in fitted:
            continue
        pipe = fitted[key]
        names = pipe.named_steps["preprocessor"].get_feature_names_out()
        importances = pipe.named_steps["model"].feature_importances_
        top = pd.DataFrame({"Feature": names, "Importance": importances}).nlargest(5, "Importance")
        print(f"\n========== TOP 5 {key.upper()} FEATURES ==========")
        print(top.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
        top.to_csv(REPORTS / f"{key.lower().replace(' ', '_')}_top5_features.csv", index=False)

    # ---------------- Supervised regression ----------------
    # The supplied CSV has no loan_amount field. Use installment as the
    # requested alternative numeric target, and exclude the classification label.
    Xr = df.drop(columns=[REG_TARGET, CLASS_TARGET])
    yr = df[REG_TARGET]
    r_num = Xr.select_dtypes(include=np.number).columns.tolist()
    r_cat = Xr.select_dtypes(exclude=np.number).columns.tolist()
    Xr_train, Xr_val, yr_train, yr_val = train_test_split(
        Xr, yr, test_size=0.20, random_state=RANDOM_STATE
    )
    reg_models = {
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(alpha=10.0),
        "Lasso": Lasso(alpha=0.01, max_iter=20000),
    }
    reg_rows = []
    for name, estimator in reg_models.items():
        pipe = Pipeline([
            ("preprocessor", make_preprocessor(r_num, r_cat)),
            ("model", estimator),
        ])
        pipe.fit(Xr_train, yr_train)
        score = pipe.score(Xr_val, yr_val)
        coefs = pipe.named_steps["model"].coef_
        zero_count = int(np.isclose(coefs, 0.0, atol=1e-8).sum())
        reg_rows.append({"Model": name, "Validation R2": score, "Zero coefficients": zero_count})
        coef_table = pd.DataFrame({
            "Feature": pipe.named_steps["preprocessor"].get_feature_names_out(),
            "Coefficient": coefs,
        })
        coef_table.to_csv(REPORTS / f"{name.lower().replace(' ', '_')}_coefficients.csv", index=False)
        print(f"\n{name}: validation R2={score:.4f}; zero coefficients={zero_count}")
        print("Largest absolute coefficients:\n", coef_table.reindex(
            coef_table.Coefficient.abs().sort_values(ascending=False).index
        ).head(8).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    reg_results = pd.DataFrame(reg_rows)
    print("\nRegression comparison:\n", reg_results.to_string(index=False))
    reg_results.to_csv(REPORTS / "regression_results.csv", index=False)

    # ---------------- Unsupervised K-Means ----------------
    cluster_cols = ["fico", "dti", "revol.util"]
    cluster_data = df[cluster_cols].copy()
    scaler = StandardScaler()
    cluster_scaled = scaler.fit_transform(cluster_data)
    ks = range(2, 9)
    inertias, silhouettes = [], []
    fitted_kmeans = {}
    for k in ks:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = km.fit_predict(cluster_scaled)
        fitted_kmeans[k] = (km, labels)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(cluster_scaled, labels))
    k_table = pd.DataFrame({"k": list(ks), "Inertia": inertias, "Silhouette": silhouettes})
    print("\n========== K-MEANS k=2..8 ==========")
    print(k_table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    k_table.to_csv(REPORTS / "kmeans_scores.csv", index=False)

    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.plot(list(ks), inertias, marker="o", label="Inertia")
    ax1.set_xlabel("Number of clusters (k)")
    ax1.set_ylabel("Inertia")
    ax1.set_xticks(list(ks))
    ax2 = ax1.twinx()
    ax2.plot(list(ks), silhouettes, marker="s", linestyle="--", label="Silhouette")
    ax2.set_ylabel("Silhouette score")
    fig.suptitle("K-Means elbow and silhouette analysis")
    fig.tight_layout()
    fig.savefig(REPORTS / "kmeans_elbow_silhouette.png", dpi=160)
    plt.close(fig)

    best_k = int(k_table.loc[k_table["Silhouette"].idxmax(), "k"])
    best_model, best_labels = fitted_kmeans[best_k]
    segmented = cluster_data.assign(cluster=best_labels)
    segment_summary = segmented.groupby("cluster")[cluster_cols].agg(["count", "mean"]).round(2)
    print(f"\nSelected k={best_k} (highest silhouette score). Segment profiles:")
    print(segment_summary.to_string())
    print("\nInterpretation guide: compare each cluster's mean FICO, debt-to-income ratio "
          "(DTI), and revolving-credit utilization with the overall averages. "
          "Higher FICO indicates stronger credit scores; higher DTI/utilization "
          "indicates more debt burden/credit usage.")
    segmented.to_csv(REPORTS / "loan_kmeans_segments.csv", index=False)

    print("\nAll outputs saved in:", REPORTS)


if __name__ == "__main__":
    main()
