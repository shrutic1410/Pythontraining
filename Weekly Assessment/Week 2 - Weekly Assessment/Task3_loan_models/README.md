# Task 3 - Supervised and Unsupervised Models

This project uses the supplied `loan_data.csv` LendingClub-style dataset (9,578 rows, 14 columns).

## Dataset choices

- **Classification target:** `not.fully.paid` (0/1), as in the earlier loan prediction task.
- **Regression target:** `installment`. The supplied CSV does not contain a `loan_amount` column, so `installment` is used as the alternative numeric target allowed by the assignment.
- **K-Means columns:** `fico`, `dti`, and `revol.util`.

## Setup

Python 3.10+ is recommended.

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install packages and run:

```bash
pip install -r requirements.txt
python task3_models.py
```

## What the script does

1. Builds preprocessing/model pipelines for Logistic Regression, Decision Tree, Random Forest (prints OOB score), and XGBoost (uses validation-set early stopping).
2. Prints validation accuracy and F1 for classification models.
3. Prints `predict()` and `predict_proba()` for five validation rows from Logistic Regression.
4. Saves the five most important features for Random Forest and XGBoost.
5. Trains Linear Regression, Ridge, and Lasso to predict `installment`; saves coefficients and counts near-zero coefficients.
6. Runs K-Means for k=2 through k=8, prints inertia and silhouette scores, and saves the elbow/silhouette plot and cluster assignments.

## Output files

Created under `reports/`:

- `classification_results.csv`
- `logistic_first_five_predictions.csv`
- `random_forest_top5_features.csv`
- `xgboost_top5_features.csv` (when XGBoost trains successfully)
- `linear_regression_coefficients.csv`, `ridge_coefficients.csv`, `lasso_coefficients.csv`
- `regression_results.csv`
- `kmeans_scores.csv`
- `kmeans_elbow_silhouette.png`
- `loan_kmeans_segments.csv`

## Notes for the report

- `predict_proba()` returns probabilities for classes 0 and 1; `predict()` returns the selected class label. The chosen class is generally the one with the larger probability (subject to the model's decision threshold).
- Random Forest's OOB score is an internal estimate based on bootstrap samples; it is not the validation score.
- Ridge shrinks coefficients but usually does not make them exactly zero. Lasso can set coefficients to zero, performing feature selection.
- Use the printed cluster profile means to describe the segments. For example, a cluster with higher mean FICO and lower DTI/utilization has a comparatively stronger/lower-burden credit profile than a cluster with lower FICO and higher DTI/utilization.
- The validation split is used for model comparison and XGBoost early stopping. Do not describe validation metrics as final test-set performance.
