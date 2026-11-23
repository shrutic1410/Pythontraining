# Task 1 – Concepts, Splits and Leakage

## Project overview

This project uses the Lending Club loan dataset to explore loan-default prediction and the foundations of a safe machine-learning workflow.

- **Dataset:** `loan_data.csv`
- **Rows and columns:** 9,578 rows × 14 columns
- **Target:** `not.fully.paid`
  - `0` = loan fully paid
  - `1` = loan not fully paid (default outcome in this exercise)
- **Features:** 13 input columns, including numeric loan/credit fields and the categorical `purpose` field.

## Folder contents

```text
task1_loan_prediction/
├── loan_data.csv
├── task1_loan_prediction.py
├── README.md
├── requirements.txt
├── .gitignore
└── reports/
    └── decision_tree_overfitting.png   # created when the script runs
```

## 1. Setup

Python 3.9 or newer is recommended.

### Windows (PowerShell or Command Prompt)

```bash
cd task1_loan_prediction
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS / Linux

```bash
cd task1_loan_prediction
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Run the project

Run this command from the project folder:

```bash
python task1_loan_prediction.py
```

The script prints the dataset inspection, split sizes, decision-tree train/validation accuracies, cross-validation results, leakage comparison, and final test metrics. It also saves the Decision Tree plot to `reports/decision_tree_overfitting.png`.

## 3. What the script demonstrates

### A. Stratified 60/20/20 split

The data is split into:

- 60% training data
- 20% validation data
- 20% test data

`random_state=42` makes the split reproducible. Stratification preserves approximately the same target-class proportions in each split. The test set is kept aside until the final evaluation.

### B. Decision Tree overfitting experiment

A `DecisionTreeClassifier` is trained with `max_depth` values of `1`, `3`, `5`, `10`, and `None`. Training and validation accuracy are printed and plotted. A large gap where training accuracy is much higher than validation accuracy is a sign of overfitting. A fully grown tree (`None`) can memorize training examples.

### C. Five-fold Logistic Regression cross-validation

A `StratifiedKFold` with five folds is used on the training partition. The script reports all fold accuracies, their mean, and their standard deviation. Preprocessing is inside a scikit-learn `Pipeline`, so each fold learns its imputation, scaling, and encoding only from that fold's training portion.

### D. Data leakage: four-line explanation

1. **Incorrect:** fitting `StandardScaler` on the complete dataset before splitting lets test-set feature statistics influence preprocessing.
2. **Correct:** split the data first, then call `fit`/`fit_transform` on training features only.
3. Apply the already-fitted scaler to validation and test features with `transform`; never fit it again on those sets.
4. The leakage and correct scores may be close, but the first evaluation is still contaminated and can give an overly optimistic or otherwise unreliable estimate.

The script compares the test accuracy from both approaches. The numeric difference is data-dependent; leakage does not guarantee that the reported score will be higher every time.

### E. Classify the four example problems

| Problem | Learning type | Typical task |
|---|---|---|
| Spam detection | Supervised | Classification |
| Customer segmentation | Unsupervised | Clustering |
| House price prediction | Supervised | Regression |
| Anomaly detection | Usually unsupervised | Outlier detection |

### F. Seven-step machine-learning workflow

1. **Problem definition:** define the business objective and prediction target.
2. **Data collection:** gather relevant historical loan and applicant data.
3. **Data cleaning:** inspect missing values, duplicates, invalid values, and data types.
4. **Exploratory data analysis:** examine distributions, class balance, and relationships.
5. **Feature engineering:** prepare useful features and encode categorical values; scale numeric values when appropriate.
6. **Model training and evaluation:** split data, train candidate models, validate, cross-validate, and evaluate once on held-out test data.
7. **Deployment and monitoring:** deploy an approved model, monitor performance and data drift, and retrain when justified.

## 4. Notes and decisions

- The target column is `not.fully.paid`; it is removed from the input features to prevent target leakage.
- `purpose` is one-hot encoded because it is categorical.
- Numeric missing values are imputed with the median and categorical missing values with the most frequent category. The supplied dataset currently has no missing values, but the pipeline remains robust to them.
- Preprocessing is performed inside pipelines to prevent information from validation/test partitions entering the fitted transformations.
- Accuracy is reported because the task asks for accuracy. The target is imbalanced, so accuracy alone is not sufficient for a real lending decision; review precision, recall, F1-score, confusion matrix, fairness, and business costs before deployment.
- This is an educational exercise, not a production credit-decision system. Do not use it to make real lending decisions.

## 5. Expected output

Exact scores depend on the installed scikit-learn version and the data. The run should include sections similar to:

```text
========== STRATIFIED DATA SPLIT ==========
Train:      ... rows (60%)
Validation: ... rows (20%)
Test:       ... rows (20%)

========== DECISION TREE: OVERFITTING ==========
Depth    1: train accuracy = ... | validation accuracy = ...
Depth    3: train accuracy = ... | validation accuracy = ...
...

========== LOGISTIC REGRESSION: 5-FOLD CV ==========
Fold accuracies: [...]
Mean accuracy: ...
Standard deviation: ...
CV: ... +/- ...

========== SCALING LEAKAGE DEMONSTRATION ==========
WRONG: scaler fit before split; test accuracy = ...
RIGHT: scaler fit on training data only; test accuracy = ...
```

Do not copy example scores into a report; use the values printed by your own run.

## 6. Git instructions

```bash
git init
git add README.md requirements.txt .gitignore task1_loan_prediction.py loan_data.csv
git commit -m "Complete Task 1 loan default workflow"
```

The `.gitignore` excludes virtual environments, Python cache files, and local secrets. Do not commit API keys, passwords, or other credentials.
