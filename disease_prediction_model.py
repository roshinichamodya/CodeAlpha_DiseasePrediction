"""
Disease Prediction from Medical Data
======================================================
Objective: Predict the possibility of diseases based on patient data.

Approach: Apply classification techniques to a structured medical dataset.

Dataset: Breast Cancer Wisconsin dataset (one of the datasets suggested in
the task sheet, alongside Heart Disease and Diabetes -- all from the UCI
ML Repository). This one is built directly into scikit-learn, so no manual
download is needed. It contains 30 numeric features computed from breast
mass measurements, with the target being malignant (0) vs benign (1).
"""

import pandas as pd  # for handling data in table (DataFrame) format
from sklearn.datasets import load_breast_cancer  # loads a real, built-in medical dataset
from sklearn.model_selection import train_test_split  # splits data into training/testing sets
from sklearn.preprocessing import StandardScaler  # scales features to a common numeric range
from sklearn.linear_model import LogisticRegression  # classification algorithm
from sklearn.svm import SVC  # Support Vector Machine, a new classification algorithm for this task
from sklearn.ensemble import RandomForestClassifier  # classification algorithm (ensemble of trees)
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
)  # metrics used to evaluate model performance

RANDOM_STATE = 42  # fixed seed so results are reproducible every time we run this


def load_data():
    data = load_breast_cancer(as_frame=True)  # loads the dataset as a pandas DataFrame
    df = data.frame  # contains both the features and the target column together
    return df


def evaluate_model(name, model, X_test, y_test):
    y_pred = model.predict(X_test)  # hard predictions: 0 or 1
    y_proba = model.predict_proba(X_test)[:, 1]  # probability of being class 1 (benign)

    print(f"\n--- {name} ---")
    print("Precision :", round(precision_score(y_test, y_pred), 3))
    print("Recall    :", round(recall_score(y_test, y_pred), 3))
    print("F1-Score  :", round(f1_score(y_test, y_pred), 3))
    print("ROC-AUC   :", round(roc_auc_score(y_test, y_proba), 3))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))


def main():
    df = load_data()

    X = df.drop(columns=["target"])  # X = all 30 measurement columns
    y = df["target"]  # y = the answer column (0 = malignant, 1 = benign)

    # split into 80% training data, 20% testing data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    print("Train size:", X_train.shape, "Test size:", X_test.shape)

    scaler = StandardScaler()  # standardizes features to mean 0, std 1
    X_train_scaled = scaler.fit_transform(X_train)  # learn scaling from training data, then apply it
    X_test_scaled = scaler.transform(X_test)  # apply the SAME scaling to test data

    # Logistic Regression and SVM need scaled data
    log_reg = LogisticRegression(max_iter=5000, random_state=RANDOM_STATE)
    log_reg.fit(X_train_scaled, y_train)

    svm = SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE)  # probability=True lets us get confidence scores, needed for ROC-AUC
    svm.fit(X_train_scaled, y_train)

    # Random Forest works fine on unscaled data
    rforest = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=RANDOM_STATE)
    rforest.fit(X_train, y_train)

    evaluate_model("Logistic Regression", log_reg, X_test_scaled, y_test)
    evaluate_model("SVM", svm, X_test_scaled, y_test)
    evaluate_model("Random Forest", rforest, X_test, y_test)

    # check which features the Random Forest relied on most
    importances = pd.Series(rforest.feature_importances_, index=X.columns)
    print("\nTop 10 feature importances (Random Forest):")
    print(importances.sort_values(ascending=False).head(10))


if __name__ == "__main__":
    main()