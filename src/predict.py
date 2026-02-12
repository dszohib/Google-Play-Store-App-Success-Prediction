import joblib
import pandas as pd

def predict_success(input_data: dict):
    model = joblib.load("models/app_success_model.pkl")

    df = pd.DataFrame([input_data])
    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1]

    return prediction, probability

if __name__ == "__main__":
    sample = {
        "Category": "GAME",
        "Reviews": 250000,
        "Size_MB": 45.5,
        "Type": "Free",
        "Price": 0.0,
        "Content_Rating": "Teen"
    }

    pred, prob = predict_success(sample)
    print("Prediction:", pred, "Probability:", prob)
