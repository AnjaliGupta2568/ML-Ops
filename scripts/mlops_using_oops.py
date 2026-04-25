"""
MLOps with MLflow — Iris Classification (OOP Style)
Same functionality as mlops_code_1.py but structured as a reusable class.
Demonstrates clean MLOps practices with Object-Oriented Programming.

Requirements:
    pip install mlflow scikit-learn matplotlib seaborn

Run MLflow UI first:
    mlflow ui --port 5000

Then run this script:
    python mlops_using_oops.py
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


class IrisClassification:
    """
    Trains, evaluates, and tracks ML models on the Iris dataset using MLflow.

    Usage:
        clf = IrisClassification()
        clf.train_logistic_regression()
        clf.train_random_forest()
        clf.load_models()
    """

    def __init__(self, experiment_name: str = "Iris_Classification_Experiment"):
        self.iris = load_iris()
        self.X = self.iris.data
        self.y = self.iris.target

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=0.25, random_state=42
        )

        mlflow.set_experiment(experiment_name)
        mlflow.set_tracking_uri("http://127.0.0.1:5000")
        os.makedirs("artifacts", exist_ok=True)

    def _save_confusion_matrix(self, conf_matrix, model_name: str) -> str:
        """Save confusion matrix as a PNG artifact and return its path."""
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        filename = f"artifacts/{model_name.lower().replace(' ', '_')}_conf_matrix_{timestamp}.png"

        plt.figure(figsize=(6, 6))
        sns.heatmap(
            conf_matrix, annot=True, fmt="d", cmap="Blues",
            xticklabels=self.iris.target_names,
            yticklabels=self.iris.target_names,
        )
        plt.title(f"Confusion Matrix — {model_name}")
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.tight_layout()
        plt.savefig(filename)
        plt.close()
        return filename

    def train_logistic_regression(self):
        """Train and log a Logistic Regression model with MLflow."""
        with mlflow.start_run():
            model = LogisticRegression(max_iter=200, C=1.0, solver='lbfgs')
            model.fit(self.X_train, self.y_train)

            preds = model.predict(self.X_test)
            accuracy = accuracy_score(self.y_test, preds)
            conf_matrix = confusion_matrix(self.y_test, preds)

            mlflow.log_params({"model": "Logistic Regression", "max_iter": 200, "C": 1.0})
            mlflow.log_metric("accuracy", accuracy)
            mlflow.log_artifact(self._save_confusion_matrix(conf_matrix, "Logistic Regression"))
            mlflow.sklearn.log_model(model, "logistic_regression_model")

            run_id = mlflow.active_run().info.run_id
            try:
                mlflow.register_model(f"runs:/{run_id}/logistic_regression_model", "Logistic_Regression_Model")
            except mlflow.exceptions.MlflowException as e:
                print(f"Registration error: {e}")

            print(f"✅ Logistic Regression Accuracy: {accuracy:.4f}")

    def train_random_forest(self):
        """Train and log a Random Forest model with MLflow."""
        with mlflow.start_run():
            model = RandomForestClassifier(
                n_estimators=10, max_depth=3, min_samples_split=10,
                random_state=0, criterion='entropy'
            )
            model.fit(self.X_train, self.y_train)

            preds = model.predict(self.X_test)
            accuracy = accuracy_score(self.y_test, preds)
            conf_matrix = confusion_matrix(self.y_test, preds)

            mlflow.log_params({"model": "Random Forest", "n_estimators": 10, "max_depth": 3, "min_samples_split": 10})
            mlflow.log_metric("accuracy", accuracy)
            mlflow.log_artifact(self._save_confusion_matrix(conf_matrix, "Random Forest"))
            mlflow.sklearn.log_model(model, "random_forest_model")

            run_id = mlflow.active_run().info.run_id
            try:
                mlflow.register_model(f"runs:/{run_id}/random_forest_model", "Random_Forest_Model")
            except mlflow.exceptions.MlflowException as e:
                print(f"Registration error: {e}")

            print(f"✅ Random Forest Accuracy: {accuracy:.4f}")

    def load_models(self):
        """Load the latest registered versions of both models from MLflow."""
        for registry_name in ["Logistic_Regression_Model", "Random_Forest_Model"]:
            try:
                mlflow.sklearn.load_model(f"models:/{registry_name}/latest")
                print(f"✅ {registry_name} loaded successfully!")
            except Exception as e:
                print(f"❌ Error loading {registry_name}: {e}")


if __name__ == "__main__":
    clf = IrisClassification()
    clf.train_logistic_regression()
    clf.train_random_forest()
    clf.load_models()
