# Task 4 - Evaluation and Tuning

## Dataset
Use the supplied `loan_data.csv` (9,578 rows, 14 columns).
- Classification target: `not.fully.paid` (0 = fully paid, 1 = not fully paid/default).
- Regression target: `installment`. The CSV does not contain `loan_amount`, so this continues the numeric target used in the previous task.

## Included work
- Accuracy, precision, recall, F1 and confusion matrix for Logistic Regression, Decision Tree, tuned Random Forest and tuned XGBoost.
- ROC curves and AUC comparison for Logistic Regression, tuned Random Forest and tuned XGBoost.
- Selects a validation threshold with at least 75% recall and reports its precision.
- `GridSearchCV` for Random Forest over three parameters: `n_estimators`, `max_depth`, `min_samples_leaf`.
- `RandomizedSearchCV` for XGBoost with `n_iter=15`.
- Ridge regression MAE, RMSE and R-squared compared with a mean-prediction baseline.
- Holds out a stratified 20% classification test set and evaluates the single validation-selected classifier once at the end.

## Setup (Windows)
Open Command Prompt in this folder:

```bash
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python task4_evaluation_tuning.py
```

## Outputs
The `reports/` folder is created automatically:
- `classification_metrics.csv`
- `confusion_matrices.csv`
- `roc_curves.png`
- `roc_auc_scores.csv`
- `selected_threshold.csv`
- `regression_metrics.csv`
- `final_test_metrics.csv`
- `final_test_confusion_matrix.csv`

The first run can take several minutes because the Random Forest grid search and 15-iteration XGBoost randomized search use 3-fold cross-validation. Test data is not used for model selection or threshold selection.
