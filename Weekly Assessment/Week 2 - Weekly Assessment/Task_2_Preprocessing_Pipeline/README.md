# Task 2 – Preprocessing, Features and Pipeline

## Project files

- `main.py` – complete preprocessing, feature engineering, model training,
  cross-validation, joblib save/load, and three-row prediction code.
- `loan_data.csv` – dataset from Task 1.
- `requirements.txt` – required Python packages.

## Dataset details

- Rows: 9,578
- Columns: 14
- Target: `not.fully.paid`
- Categorical source column: `purpose`
- Numeric source columns: 12
- Original missing values: 0

The dataset does not contain a raw date, raw annual income, or a loan amount.
Therefore, the script does not invent those values:
- It creates `income_installment_interaction` using `log.annual.inc` and
  `installment` as an available proxy for the requested interaction.
- It creates `log_revol_bal` with `log1p(revol.bal)` as the log-transformed
  skewed monetary feature.
- It creates `credit_history_years` from `days.with.cr.line` as a time-related
  feature. If a real date column named `application_date`, `issue_date`,
  `loan_date`, or `date` is supplied, the script also decomposes it into
  year, month, and day.

For the ordinal encoding requirement, `fico` is grouped into ordered
`Low`, `Medium`, and `High` bands. The nominal `purpose` column is one-hot
encoded; it is not incorrectly treated as ordinal.

## Setup

Use Python 3.9 or later. Open a terminal in this project folder.

### 1. Create and activate a virtual environment (recommended)

Windows:
```bash
python -m venv venv
venv\Scripts\activate
```

macOS/Linux:
```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install packages

```bash
pip install -r requirements.txt
```

### 3. Run the project

```bash
python main.py
```

## What the script does

1. Separates features and target.
2. Creates engineered features inside an sklearn transformer.
3. Uses `SimpleImputer(strategy="median")` for numeric columns.
4. Uses `SimpleImputer(strategy="most_frequent")` for categorical columns.
5. Uses `OneHotEncoder` for `purpose`.
6. Uses `OrdinalEncoder` for ordered FICO bands.
7. Builds a `ColumnTransformer` inside a complete `Pipeline`.
8. Compares 5-fold stratified CV accuracy for median and KNN imputation.
9. Fits the median-imputation pipeline and evaluates a held-out test set.
10. Saves the full fitted pipeline as `loan_pipeline.joblib`.
11. Loads the saved pipeline and predicts three raw test rows.

Preprocessing is part of the pipeline passed to `cross_val_score`, so
imputation, scaling, and encoding are fitted separately inside each fold.

## Generated output

After running, the folder will contain:
- `loan_pipeline.joblib` – saved fitted preprocessing + model pipeline.
- `three_row_predictions.csv` – three raw rows and their predictions.

Prediction meaning:
- `0` = fully paid
- `1` = not fully paid

The exact accuracy and predictions are printed when you run the script.
They depend on the installed library versions and the dataset split; the
example accuracy in the assignment is not guaranteed.
