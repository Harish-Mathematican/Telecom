"""Loads the customer data, trains the churn models and measures them."""
from pathlib import Path

import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA = Path(__file__).resolve().parent / "source-code" / "datasets" / "telecom_churn.csv"
NUMBERS = ["tenure", "MonthlyCharges", "TotalCharges"]


def load_data(path=DATA):
    data = pd.read_csv(path)
    # New customers have a blank total because they have not paid a bill yet.
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce").fillna(0)
    return data


def split(data):
    """Keeps 20% of customers aside. The models never see them during training."""
    inputs = data.drop(columns=["customerID", "Churn"])
    left = (data["Churn"] == "Yes").astype(int)
    return train_test_split(inputs, left, test_size=0.2, random_state=42, stratify=left)


def make_models(inputs):
    words = [name for name in inputs.columns if name not in NUMBERS]

    def pipeline(model):
        columns = make_column_transformer(
            (StandardScaler(), NUMBERS),
            (OneHotEncoder(handle_unknown="ignore", sparse_output=False), words),
        )
        return make_pipeline(columns, model)

    return {
        "Logistic regression": pipeline(LogisticRegression(max_iter=2000, class_weight="balanced")),
        "Random forest": pipeline(
            RandomForestClassifier(300, max_depth=10, class_weight="balanced", random_state=42)
        ),
        "Gradient boosting": pipeline(GradientBoostingClassifier(random_state=42)),
    }


def evaluate():
    """Trains every model and returns its scores on the customers kept aside."""
    train_x, test_x, train_y, test_y = split(load_data())
    rows = [{"Model": "Always say 'stays'", "Accuracy": 1 - test_y.mean(), "Precision": 0.0,
             "Recall": 0.0, "ROC AUC": 0.5}]
    for name, model in make_models(train_x).items():
        chance = model.fit(train_x, train_y).predict_proba(test_x)[:, 1]
        guess = chance >= 0.5
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(test_y, guess),
            "Precision": precision_score(test_y, guess),
            "Recall": recall_score(test_y, guess),
            "ROC AUC": roc_auc_score(test_y, chance),
        })
    return pd.DataFrame(rows).set_index("Model")


if __name__ == "__main__":
    print(evaluate().round(3).to_string())
