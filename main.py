import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV, learning_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.svm import SVC
from imblearn.over_sampling import SMOTE
import lightgbm as lgb

data = pd.read_csv("dataset/diabetes_dataset.csv")

if "Unnamed: 0" in data.columns:
    data = data.drop(columns=["Unnamed: 0"])
if "Alcohol_Consumption" in data.columns:
    data = data.drop(columns=["Alcohol_Consumption"])

if "Fasting_Blood_Glucose" in data.columns and "BMI" in data.columns:
    data["BMI_Glucose"] = data["BMI"] * data["Fasting_Blood_Glucose"]

if "Physical_Activity_Level" in data.columns and "Age" in data.columns:
    data["Age_Exercise"] = data["Age"] * data["Physical_Activity_Level"].apply(lambda x: 1 if x == "High" else 0)

le = LabelEncoder()
for column in data.select_dtypes(include=["object"]).columns:
    data[column] = le.fit_transform(data[column])

numerical_columns = data.select_dtypes(include=["number"]).columns
scaler = StandardScaler()
data[numerical_columns] = scaler.fit_transform(data[numerical_columns])

target_column = "Family_History_of_Diabetes"
X = data.drop(columns=[target_column])
y = data[target_column].apply(lambda x: 1 if x > 0 else 0)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)

param_grid_rf = {
    "n_estimators": [100, 200],
    "max_depth": [10, 20, None],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2]
}
rf_model = RandomForestClassifier(random_state=42)
grid_search_rf = GridSearchCV(rf_model, param_grid_rf, cv=5, n_jobs=-1, verbose=1)
grid_search_rf.fit(X_train, y_train)

param_grid_lgb = {
    "num_leaves": [31, 50],
    "max_depth": [10, 20],
    "learning_rate": [0.01, 0.1],
    "n_estimators": [50, 100]
}
lgb_model = lgb.LGBMClassifier(random_state=42)
grid_search_lgb = GridSearchCV(lgb_model, param_grid_lgb, cv=5, n_jobs=-1, verbose=1)
grid_search_lgb.fit(X_train, y_train)

param_grid_svm = {
    "C": [0.1, 1, 10],
    "kernel": ["linear", "rbf"],
    "gamma": ["scale", "auto"]
}
svm_model = SVC(probability=True, random_state=42)
grid_search_svm = GridSearchCV(svm_model, param_grid_svm, cv=5, n_jobs=-1, verbose=1)
grid_search_svm.fit(X_train, y_train)

best_rf = grid_search_rf.best_estimator_
best_lgb = grid_search_lgb.best_estimator_
best_svm = grid_search_svm.best_estimator_

models = {
    "RandomForest": best_rf,
    "LightGBM": best_lgb,
    "SVM": best_svm
}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"{name} Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"{name} Confusion Matrix")
    plt.show()
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.2f})")
        plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
        plt.title(f"{name} ROC Curve")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.legend()
        plt.show()

stacking_model = StackingClassifier(
    estimators=[("rf", best_rf), ("lgb", best_lgb), ("svm", best_svm)],
    final_estimator=LogisticRegression()
)
stacking_model.fit(X_train, y_train)
y_pred_stack = stacking_model.predict(X_test)
stack_acc = accuracy_score(y_test, y_pred_stack)
print(f"Stacking Model Accuracy: {stack_acc:.4f}")

train_sizes, train_scores, test_scores = learning_curve(
    best_rf, X_train, y_train, cv=5, n_jobs=-1, train_sizes=np.linspace(0.1, 1.0, 5)
)
plt.plot(train_sizes, np.mean(train_scores, axis=1), label="Train Score")
plt.plot(train_sizes, np.mean(test_scores, axis=1), label="Test Score")
plt.xlabel("Training Size")
plt.ylabel("Score")
plt.title("RandomForest Learning Curve")
plt.legend()
plt.show()
