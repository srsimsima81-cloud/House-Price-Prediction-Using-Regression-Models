import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import os

def load_and_prepare_data():

    file_path = "data/housing.csv"

    # CREATE DATA IF NOT EXISTS
    if not os.path.exists(file_path):

        print("📦 Creating synthetic dataset...")

        np.random.seed(42)
        rows = 1000

        data = pd.DataFrame({
            "area": np.random.randint(500, 4000, rows),
            "bedrooms": np.random.randint(1, 6, rows),
            "bathrooms": np.random.randint(1, 5, rows),
            "age": np.random.randint(0, 30, rows),
            "parking": np.random.randint(0, 3, rows),
            "location": np.random.choice(["Urban", "Suburban", "Rural"], rows),
            "furnished": np.random.choice(["Yes", "No"], rows)
        })

        data["price"] = (
            data["area"] * 120 +
            data["bedrooms"] * 500000 +
            data["bathrooms"] * 300000 -
            data["age"] * 20000 +
            data["parking"] * 200000 +
            np.where(data["location"] == "Urban", 1500000, 0) +
            np.where(data["location"] == "Suburban", 700000, 0) +
            np.where(data["furnished"] == "Yes", 400000, 0) +
            np.random.randint(-200000, 200000, rows)
        )

        data.to_csv(file_path, index=False)

    else:
        data = pd.read_csv(file_path)

    # ENCODING
    le1 = LabelEncoder()
    le2 = LabelEncoder()

    data["location"] = le1.fit_transform(data["location"])
    data["furnished"] = le2.fit_transform(data["furnished"])

    X = data.drop("price", axis=1)
    y = data["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    return X_train, X_test, y_train, y_test, data