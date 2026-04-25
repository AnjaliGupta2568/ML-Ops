"""
MLOps with MLflow — Iris Classification (Procedural Style)
Trains Logistic Regression and Random Forest on the Iris dataset,
logs params/metrics/confusion matrix images, and registers models.

Requirements:
    pip install mlflow scikit-learn matplotlib seaborn

Run MLflow UI first:
    mlflow ui --port 5000

Then run this script:
    python mlops_code_1.py
"""

import os
import time
import mlflow
import mlflow.sklearn
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# ── 1. Load and split dataset ──────────────────────────────────────────────────
iris = load_iris()
X, y = iris.data, iris.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# ── 2. Setup MLflow experiment ─────────────────────────────────────────────────
mlflow.set_experiment("Iris_Classification_Experiment")
mlflow.set_tracking_uri("http://127.0.0.1:5000")

os.makedirs("artifacts", exist_ok=True)


def save_confusion_matrix(conf_matrix, model_name):
    """Save confusion matrix as a PNG and return the file path."""
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    filename = f"artifacts/{model_name.lower().replace(' ', '_')}_conf_matrix_{timestamp}.png"

    plt.figure(figsize=(6, 6))
    sns.heatmap(
        conf_matrix, annot=True, fmt="d", cmap="Blues",
        xticklabels=iris.target_names, yticklabels=iris.target_names
    )
    plt.title(f"Confusion Matrix — {model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    return filename


# ── 3. Logistic Regression ─────────────────────────────────────────────────────
with mlflow.start_run():
    lr_model = LogisticRegression(max_iter=2000, C=1.0, solver='lbfgs')
    lr_model.fit(X_train, y_train)

    lr_preds = lr_model.predict(X_test)
    lr_accuracy = accuracy_score(y_test, lr_preds)
    lr_conf_matrix = confusion_matrix(y_test, lr_preds)

    mlflow.log_params({"model": "Logistic Regression", "max_iter": 2000, "C": 1.0})
    mlflow.log_metric("accuracy", lr_accuracy)
    mlflow.log_artifact(save_confusion_matrix(lr_conf_matrix, "Logistic Regression"))
    mlflow.sklearn.log_model(lr_model, "logistic_regression_model")

    run_id = mlflow.active_run().info.run_id
    try:
        mlflow.register_model(f"runs:/{run_id}/logistic_regression_model", "Logistic_Regression_Model")
    except mlflow.exceptions.MlflowException as e:
        print(f"Registration error: {e}")

    print(f"✅ Logistic Regression Accuracy: {lr_accuracy:.4f}")

# ── 4. Random Forest ───────────────────────────────────────────────────────────
with mlflow.start_run():
    rf_model = RandomForestClassifier(
        n_estimators=10, max_depth=3, min_samples_split=10,
        random_state=0, criterion='entropy'
    )
    rf_model.fit(X_train, y_train)

    rf_preds = rf_model.predict(X_test)
    rf_accuracy = accuracy_score(y_test, rf_preds)
    rf_conf_matrix = confusion_matrix(y_test, rf_preds)

    mlflow.log_params({"model": "Random Forest", "n_estimators": 10, "max_depth": 3, "min_samples_split": 10})
    mlflow.log_metric("accuracy", rf_accuracy)
    mlflow.log_artifact(save_confusion_matrix(rf_conf_matrix, "Random Forest"))
    mlflow.sklearn.log_model(rf_model, "random_forest_model")

    run_id = mlflow.active_run().info.run_id
    try:
        mlflow.register_model(f"runs:/{run_id}/random_forest_model", "Random_Forest_Model")
    except mlflow.exceptions.MlflowException as e:
        print(f"Registration error: {e}")

    print(f"✅ Random Forest Accuracy: {rf_accuracy:.4f}")

# ── 5. Load registered models ──────────────────────────────────────────────────
for model_name, registry_name in [
    ("Logistic Regression", "Logistic_Regression_Model"),
    ("Random Forest",       "Random_Forest_Model"),
]:
    try:
        loaded = mlflow.sklearn.load_model(f"models:/{registry_name}/latest")
        print(f"✅ {model_name} loaded successfully from registry.")
    except Exception as e:
        print(f"❌ Error loading {model_name}: {e}")
