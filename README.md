# 📊 MLOps with MLflow — Practice Project

A hands-on MLOps project demonstrating experiment tracking, model comparison, registration, and deployment using **MLflow** and **scikit-learn**.

---

## 📁 Project Structure

```
mlops-project/
├── notebooks/
│   ├── 01_first_experiment.ipynb       # Logistic Regression + MLflow tracking
│   ├── 02_second_experiment.ipynb      # Compare 4 models on imbalanced data
│   └── 03_model_registration.ipynb     # Register, load & promote best model
├── scripts/
│   ├── mlops_code_1.py                 # Procedural style — Iris classification
│   └── mlops_using_oops.py             # OOP style — same logic as a class
├── .gitignore
├── requirements.txt
└── README.md
```

---

## ⚡ Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Start the MLflow tracking server
mlflow ui --port 5000

# 3. Open http://127.0.0.1:5000 in your browser

# 4. Run any script or open a notebook
python scripts/mlops_code_1.py
python scripts/mlops_using_oops.py
```

---

## 📓 What Each File Does

| File | Description |
|---|---|
| `01_first_experiment.ipynb` | Basic MLflow tracking — log params, metrics, and a Logistic Regression model |
| `02_second_experiment.ipynb` | Compare LR, Random Forest, XGBoost, and XGBoost+SMOTE side by side in MLflow |
| `03_model_registration.ipynb` | Register best model, load it by version, and promote to production alias |
| `mlops_code_1.py` | Procedural script — trains LR & RF on Iris, logs confusion matrix images |
| `mlops_using_oops.py` | OOP version of above — same logic wrapped in a reusable `IrisClassification` class |

---

## 🧠 Concepts Covered

- **Experiment Tracking** — log parameters, metrics, and artifacts per run
- **Model Comparison** — compare multiple algorithms in the MLflow UI
- **Class Imbalance** — handle skewed datasets using SMOTETomek
- **Model Registry** — register, version, and manage models
- **Model Promotion** — copy a model version to a production alias
- **OOP in MLOps** — structure ML code as reusable, maintainable classes

---

## 🛠️ Tech Stack

- [MLflow](https://mlflow.org/) — experiment tracking & model registry
- [scikit-learn](https://scikit-learn.org/) — ML models
- [XGBoost](https://xgboost.readthedocs.io/) — gradient boosting
- [imbalanced-learn](https://imbalanced-learn.org/) — SMOTETomek resampling
- [Matplotlib](https://matplotlib.org/) + [Seaborn](https://seaborn.pydata.org/) — confusion matrix plots
