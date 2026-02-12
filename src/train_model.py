import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier
import joblib

def train_model(data_path="outputs/cleaned_apps.csv"):
    df = pd.read_csv(data_path)

    X = df[["Category", "Reviews", "Size_MB", "Type", "Price", "Content_Rating"]]
    y = df["Success"]

    categorical_features = ["Category", "Type", "Content_Rating"]
    numeric_features = ["Reviews", "Size_MB", "Price"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", "passthrough", numeric_features)
        ]
    )

    model = RandomForestClassifier(n_estimators=200, random_state=42)

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    os.makedirs("models", exist_ok=True)
    joblib.dump(pipeline, "models/app_success_model.pkl")

    os.makedirs("outputs", exist_ok=True)
    with open("outputs/model_results.txt", "w") as f:
        f.write(f"Accuracy: {acc}\n\n")
        f.write(report)

    print("✅ Model trained successfully!")
    print("Accuracy:", acc)

    return pipeline

if __name__ == "__main__":
    train_model()
