
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

# 1. Load dataset
df = pd.read_csv("loan_data.csv")

TARGET = "not.fully.paid"

X = df.drop(columns=[TARGET])
y = df[TARGET]

print("Dataset shape:", df.shape)
print("\nMissing values:\n", df.isnull().sum())
print("\nTarget distribution:\n", y.value_counts())

# 2. Train, validation and test split (60/20/20)

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.40,
    random_state=42, stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50,
    random_state=42, stratify=y_temp
)

print("\nData split:")
print("Train:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)

# 3. Preprocessing

num_cols = X.select_dtypes(include=np.number).columns.tolist()
cat_cols = X.select_dtypes(exclude=np.number).columns.tolist()

preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), num_cols),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), cat_cols)
])

# 4. Decision Tree - Overfitting

depths = [1, 3, 5, 10, None]
train_scores = []
val_scores = []

print("\nDecision Tree Results:")

for depth in depths:

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    train_acc = accuracy_score(
        y_train, model.predict(X_train)
    )

    val_acc = accuracy_score(
        y_val, model.predict(X_val)
    )

    train_scores.append(train_acc)
    val_scores.append(val_acc)

    print(
        f"Depth: {str(depth):5} "
        f"Train: {train_acc:.4f} "
        f"Validation: {val_acc:.4f}"
    )

# Plot accuracy

plt.figure(figsize=(8, 5))

plt.plot(
    ["1", "3", "5", "10", "None"],
    train_scores, marker="o", label="Train"
)

plt.plot(
    ["1", "3", "5", "10", "None"],
    val_scores, marker="o", label="Validation"
)

plt.xlabel("Tree Depth")
plt.ylabel("Accuracy")
plt.title("Overfitting Analysis")
plt.legend()
plt.grid()
plt.show()

# 5. Logistic Regression - 5 Fold CV

log_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scores = cross_val_score(
    log_model,
    X_train,
    y_train,
    cv=cv,
    scoring="accuracy"
)

print("\nCross Validation Scores:", scores)
print("Mean:", scores.mean())
print("Standard Deviation:", scores.std())

# 6. Data Leakage Demonstration

# WRONG: Fit scaler on entire dataset
scaler_wrong = StandardScaler()

scaler_wrong.fit(X[num_cols])

X_train_wrong = scaler_wrong.transform(X_train[num_cols])
X_test_wrong = scaler_wrong.transform(X_test[num_cols])

print("\nWrong scaling: scaler fitted on entire dataset.")

# CORRECT: Fit scaler only on training dataset
scaler_correct = StandardScaler()

X_train_correct = scaler_correct.fit_transform(
    X_train[num_cols]
)

X_test_correct = scaler_correct.transform(
    X_test[num_cols]
)

print("Correct scaling: scaler fitted only on training data.")

print(
    "Training mean:",
    np.round(X_train_correct.mean(axis=0)[:5], 4)
)

print(
    "Test mean:",
    np.round(X_test_correct.mean(axis=0)[:5], 4)
)

# 7. Classify ML problems

problems = {
    "Spam Detection": "Supervised",
    "Customer Segmentation": "Unsupervised",
    "House Price Prediction": "Supervised",
    "Anomaly Detection": "Unsupervised"
}

print("\nML Problem Classification:")

for problem, category in problems.items():
    print(problem, ":", category)

# Final test evaluation using Logistic Regression

log_model.fit(X_train, y_train)

predictions = log_model.predict(X_test)

print("\nFinal Test Accuracy:")
print(accuracy_score(y_test, predictions))

print("\nClassification Report:")
print(classification_report(y_test, predictions))
