import mlflow
import mlflow.sklearn
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
from dagshub import init

# Init Dags
init(
    repo_owner="Raniah1403",
    repo_name="loan-approval-mlflow",
    mlflow=True
)

mlflow.set_tracking_uri(
    "https://dagshub.com/Raniah1403/loan-approval-mlflow.mlflow"
)

mlflow.set_experiment("Loan Approval Advance Model")

# Load dataset
df = pd.read_csv("loan_approval_preprocessing.csv")

X = df.drop(columns="loan_approved")
y = df["loan_approved"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

with mlflow.start_run():

    param_grid = {
        "C": [0.01, 0.1, 1, 10],
        "solver": ["liblinear", "saga"],
        "penalty": ["l1", "l2"],
        "class_weight": [None, "balanced"]
    }

    base_model = LogisticRegression(max_iter=1000)

    grid = GridSearchCV(
        base_model,
        param_grid,
        cv=5,
        scoring="accuracy"
    )

    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    best_params = grid.best_params_

    mlflow.log_params(best_params)

    y_pred = best_model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)

    mlflow.log_metrics({
        "accuracy": acc,
        "precision": prec,
        "recall": rec
    })

    # Confusion matrix artifact
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d")
    plt.title("Confusion Matrix")
    plt.savefig("confusion_matrix.png")
    plt.close()

    mlflow.log_artifact("confusion_matrix.png")

    # Dataset snapshot artifact
    df.head(20).to_csv("data_sample.csv", index=False)
    mlflow.log_artifact("data_sample.csv")

    # Log model
    mlflow.sklearn.log_model(best_model, "model")

    print("Best Params:", best_params)
    print("Accuracy:", acc)
