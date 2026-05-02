import streamlit as st
import numpy as np
import pandas as pd
import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor

# ----------------------------
# PATHS
# ----------------------------
DATA_PATH = "data/housing.csv"
MODEL_PATH = "models/house_model.pkl"
OUTPUT_PATH = "outputs/results.txt"
IMAGE_PATH_1 = "images/price_distribution.png"
IMAGE_PATH_2 = "images/correlation.png"

os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)
os.makedirs("images", exist_ok=True)

# ----------------------------
# UI CONFIG
# ----------------------------
st.set_page_config(page_title="House AI", layout="centered")

st.markdown("""
<style>
body {
    background-color: #05070f;
}

/* TITLE NEON */
h1 {
    color: #00c8ff;
    text-align: center;
    text-shadow: 0 0 10px #00c8ff, 0 0 20px #0066ff;
}

/* BUTTON NEON ONLY */
.stButton>button {
    background: transparent;
    border: 1px solid #00c8ff;
    color: #00c8ff;
    font-weight: bold;
    border-radius: 10px;
    height: 50px;
    width: 100%;
    box-shadow: 0 0 8px #00c8ff;
    transition: 0.3s;
}

.stButton>button:hover {
    box-shadow: 0 0 20px #00c8ff;
    transform: scale(1.02);
}

/* RESULT TEXT */
.result {
    color: #00c8ff;
    font-size: 24px;
    font-weight: bold;
    text-align: center;
    margin-top: 20px;
    text-shadow: 0 0 8px #00c8ff;
}
</style>
""", unsafe_allow_html=True)

# ----------------------------
# CREATE DATASET
# ----------------------------
def create_data():
    np.random.seed(42)
    n = 1000

    data = pd.DataFrame({
        "area": np.random.randint(500, 4000, n),
        "bedrooms": np.random.randint(1, 6, n),
        "bathrooms": np.random.randint(1, 5, n),
        "age": np.random.randint(0, 30, n),
        "parking": np.random.randint(0, 3, n),
        "location": np.random.choice(["Urban", "Suburban", "Rural"], n),
        "furnished": np.random.choice(["Yes", "No"], n)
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
        np.random.randint(-200000, 200000, n)
    )

    data.to_csv(DATA_PATH, index=False)
    return data

# ----------------------------
# TRAIN MODEL
# ----------------------------
def train_model(data):

    le_loc = LabelEncoder()
    le_fur = LabelEncoder()

    data["location"] = le_loc.fit_transform(data["location"])
    data["furnished"] = le_fur.fit_transform(data["furnished"])

    X = data.drop("price", axis=1)
    y = data["price"]

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)

    joblib.dump(model, MODEL_PATH)
    return model, data

# ----------------------------
# LOAD OR TRAIN
# ----------------------------
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
    data = pd.read_csv(DATA_PATH)
else:
    data = create_data()
    model, data = train_model(data)

# ----------------------------
# TITLE
# ----------------------------
st.title("🏡 House Price Prediction AI")

# ----------------------------
# INPUTS
# ----------------------------
area = st.slider("Area (sq ft)", 500, 5000, 1500)
bedrooms = st.selectbox("Bedrooms", [1,2,3,4,5])
bathrooms = st.selectbox("Bathrooms", [1,2,3,4])
age = st.slider("Age of Property", 0, 50, 10)
parking = st.selectbox("Parking", [0,1,2])
location = st.selectbox("Location", ["Urban","Suburban","Rural"])
furnished = st.selectbox("Furnished", ["Yes","No"])

map_loc = {"Urban":2, "Suburban":1, "Rural":0}
map_fur = {"Yes":1, "No":0}

# ----------------------------
# PREDICTION
# ----------------------------
if st.button("💲 Predict House Price"):

    input_data = np.array([[area, bedrooms, bathrooms, age, parking,
                            map_loc[location], map_fur[furnished]]])

    price = model.predict(input_data)[0]

    # ----------------------------
    # OUTPUT FILE (SAFE UTF-8)
    # ----------------------------
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write("HOUSE PRICE PREDICTION REPORT\n")
        f.write(f"Predicted Price: ₹ {price}\n")
        f.write(f"Area: {area}\nBedrooms: {bedrooms}\n")
        f.write(f"Location: {location}\nFurnished: {furnished}\n")

    # ----------------------------
    # FIXED PLOT 1 (READABLE)
    # ----------------------------
    plt.figure(figsize=(10,6), dpi=120)
    sns.histplot(data["price"], bins=30, kde=True, color="#00c8ff")
    plt.title("House Price Distribution", fontsize=14)
    plt.xlabel("Price", fontsize=12)
    plt.ylabel("Count", fontsize=12)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(IMAGE_PATH_1, bbox_inches="tight")
    plt.close()

    # ----------------------------
    # FIXED PLOT 2 (READABLE HEATMAP)
    # ----------------------------
    numeric_data = data.select_dtypes(include=["int64", "float64"])

    plt.figure(figsize=(10,7), dpi=120)
    sns.heatmap(
        numeric_data.corr(),
        cmap="Blues",
        annot=True,
        fmt=".1f",
        linewidths=0.5
    )

    plt.title("Feature Correlation Heatmap", fontsize=14)
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(IMAGE_PATH_2, bbox_inches="tight")
    plt.close()

    # ----------------------------
    # RESULT UI
    # ----------------------------
    st.markdown(f"""
    <div class="result">
        💲 Predicted Price: ₹ {int(price):,}
    </div>
    """, unsafe_allow_html=True)

    st.image(IMAGE_PATH_1, use_container_width=True)
    st.image(IMAGE_PATH_2, use_container_width=True)

    st.success("All outputs generated successfully ✔")