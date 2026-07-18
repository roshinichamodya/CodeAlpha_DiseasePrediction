# CodeAlpha_DiseasePrediction

## Task 4 — Disease Prediction from Medical Data (CodeAlpha Machine Learning Internship)

### Objective
Predict the possibility of disease based on patient data, as part of the
CodeAlpha ML internship task list.

### Approach
- Used the Breast Cancer Wisconsin dataset (built into scikit-learn), containing
  30 numeric features computed from breast mass measurements.
- Split the data into training (80%) and test (20%) sets.
- Scaled features using StandardScaler for algorithms sensitive to feature scale.
- Trained and compared three classification algorithms:
  - Logistic Regression
  - Support Vector Machine (SVM)
  - Random Forest
- Evaluated each model using Precision, Recall, F1-Score, ROC-AUC, and a
  confusion matrix.
- Analyzed feature importance using the Random Forest model.

### Results
| Model               | Precision | Recall | F1-Score | ROC-AUC |
|----------------------|-----------|--------|----------|---------|
| Logistic Regression  | 0.986     | 0.986  | 0.986    | 0.995   |
| SVM                  | 0.986     | 0.986  | 0.986    | 0.995   |
| Random Forest        | 0.959     | 0.972  | 0.966    | 0.994   |

Logistic Regression and SVM performed best on this dataset. The most
influential features were worst perimeter, worst area, and worst concave points.

### How to run
pip install -r requirements.txt
python disease_prediction_model.py

### Tools used
Python, Pandas, Scikit-learn