import pandas as pd
import numpy as np
import os
import random

def generate_dataset():
    os.makedirs("data", exist_ok=True)

    categories = ["GAME", "EDUCATION", "BUSINESS", "FINANCE", "LIFESTYLE", "TOOLS", "HEALTH", "SOCIAL"]
    content_ratings = ["Everyone", "Teen", "Mature 17+", "Everyone 10+"]
    app_types = ["Free", "Paid"]

    rows = []
    for i in range(2000):
        category = random.choice(categories)
        app_type = random.choice(app_types)
        content_rating = random.choice(content_ratings)

        reviews = np.random.randint(10, 500000)
        size_mb = round(np.random.uniform(2, 100), 2)

        if app_type == "Paid":
            price = round(np.random.uniform(0.99, 49.99), 2)
        else:
            price = 0.0

        installs = np.random.choice([1000, 5000, 10000, 50000, 100000, 500000, 1000000], p=[0.1,0.1,0.15,0.2,0.2,0.15,0.1])
        rating = round(np.random.uniform(2.5, 5.0), 2)

        rows.append([f"App_{i}", category, reviews, size_mb, app_type, price, installs, content_rating, rating])

    df = pd.DataFrame(rows, columns=[
        "App", "Category", "Reviews", "Size_MB", "Type", "Price", "Installs", "Content_Rating", "Rating"
    ])

    df.to_csv("data/playstore_apps.csv", index=False)
    print("✅ Dataset created: data/playstore_apps.csv")

if __name__ == "__main__":
    generate_dataset()
