import joblib
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

# ==========================================
# 1. Load Dataset & Preprocess
# ==========================================
print("--- Loading Breast Cancer Dataset ---")
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

# Train-Test Split (80/20 with stratification)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Feature Scaling (Crucial for SVM and KNN)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Save scaler for deployment
joblib.dump(scaler, "cancer_scaler.pkl")

# ==========================================
# 2. Hyperparameter Tuning (SVM)
# ==========================================
print("\n--- Hyperparameter Tuning on SVM ---")
param_grid = {
    "C": [0.1, 1, 10, 20],
    "kernel": ["linear", "rbf"],
    "gamma": ["scale", "auto"],
}

# Grid Search CV
grid_svm = GridSearchCV(
    SVC(probability=True), param_grid, cv=5, scoring="accuracy", n_jobs=-1
)
grid_svm.fit(X_train_scaled, y_train)
print(f"GridSearchCV Best Params: {grid_svm.best_params_}")
print(f"GridSearchCV Best Score: {grid_svm.best_score_:.4f}")

# Randomized Search CV
random_svm = RandomizedSearchCV(
    SVC(probability=True),
    param_grid,
    n_iter=5,
    cv=5,
    scoring="accuracy",
    random_state=42,
)
random_svm.fit(X_train_scaled, y_train)
print(f"RandomizedSearchCV Best Params: {random_svm.best_params_}")

# ==========================================
# 3. Model Training & Comparison
# ==========================================
print("\n--- Training Models & Ensemble Methods ---")

models = {
    "SVM (Best GridSearch)": grid_svm.best_estimator_,
    "KNN (n_neighbors=5)": KNeighborsClassifier(n_neighbors=5),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, max_depth=5, random_state=42
    ),
    "AdaBoost": AdaBoostClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42
    ),
    "XGBoost": XGBClassifier(
        n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42
    ),
}

results = []

for name, model in models.items():
    # Fit scaled features for SVM/KNN, raw features for tree-based models
    if name in ["SVM (Best GridSearch)", "KNN (n_neighbors=5)"]:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    results.append({"Model": name, "Test Accuracy (%)": round(acc * 100, 2)})

# ==========================================
# 4. Save Best Model
# ==========================================
df_results = pd.DataFrame(results).sort_values(
    by="Test Accuracy (%)", ascending=False
)
print("\n=== Final Model Comparison ===")
print(df_results.to_string(index=False))

best_model_name = df_results.iloc[0]["Model"]
best_model = models[best_model_name]
print(f"\nSaving Best Model ({best_model_name})...")

joblib.dump(best_model, "cancer_classifier_model.pkl")
print("Model and Scaler successfully saved!")