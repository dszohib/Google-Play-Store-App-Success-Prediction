import pandas as pd
import os

def preprocess_data(input_path="data/playstore_apps.csv", output_path="outputs/cleaned_apps.csv"):
    os.makedirs("outputs", exist_ok=True)

    df = pd.read_csv(input_path)

    df["Price"] = df["Price"].fillna(0)
    df["Rating"] = df["Rating"].fillna(df["Rating"].mean())

    df["Success"] = ((df["Installs"] >= 100000) & (df["Rating"] >= 4.0)).astype(int)

    df.to_csv(output_path, index=False)
    print(f"✅ Cleaned dataset saved: {output_path}")

    return df

if __name__ == "__main__":
    preprocess_data()
