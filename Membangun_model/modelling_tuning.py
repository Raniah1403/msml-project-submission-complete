import mlflow
import pandas as pd
from mlflow.data.pandas_dataset import from_pandas
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

# Load dataset preprocessing
df = pd.read_csv("loan_approval_preprocessing.csv")

X = df.drop(columns="loan_approved")
y = df["loan_approved"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Loan Approval Skilled Model")

with mlflow.start_run():
    dataset = from_pandas(df, source="loan_approval_preprocessing.csv")
    mlflow.log_input(dataset, context="training")

    param_grid = {
        "C": [0.01, 0.1, 1, 10],
        "solver": ["liblinear", "saga"],
        "penalty": ["l1", "l2"],
        "class_weight": [None, "balanced"]
    }

    model = LogisticRegression(max_iter=1000)

    grid = GridSearchCV(
        model,
        param_grid,
        cv=5,
        scoring="accuracy"
    )

    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    best_params = grid.best_params_

    # Manual logging
    mlflow.log_params(best_params)

    y_pred = best_model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    mlflow.log_metric("accuracy", acc)
    mlflow.log_metric("precision", precision)
    mlflow.log_metric("recall", recall)
    mlflow.log_metric("true_negative", tn)
    mlflow.log_metric("false_positive", fp)
    mlflow.log_metric("false_negative", fn)
    mlflow.log_metric("true_positive", tp)

    # Log model
    mlflow.sklearn.log_model(sk_model=best_model, artifact_path="model_skilled")

    print("Best Params:", best_params)
    print("Accuracy:", acc)
    print("Precision:", precision)
    print("Recall:", recall)
