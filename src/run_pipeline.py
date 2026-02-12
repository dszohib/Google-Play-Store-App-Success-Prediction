from generate_data import generate_dataset
from preprocess import preprocess_data
from train_model import train_model

def run_pipeline():
    print("🚀 Running Full Pipeline...")

    generate_dataset()
    preprocess_data()
    train_model()

    print("✅ Pipeline Completed Successfully!")

if __name__ == "__main__":
    run_pipeline()
