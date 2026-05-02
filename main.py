import os
from src.preprocess import load_and_prepare_data
from src.train import train_model, evaluate_model
from src.predict import save_outputs

# Ensure folders exist (NO EMPTY DIR ISSUE)
os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)
os.makedirs("images", exist_ok=True)

print("\n🚀 Starting House Price Prediction Pipeline...\n")

# STEP 1: DATA
X_train, X_test, y_train, y_test, data = load_and_prepare_data()

# STEP 2: TRAIN MODEL
model = train_model(X_train, y_train)

# STEP 3: EVALUATION
metrics, predictions = evaluate_model(model, X_test, y_test)

# STEP 4: SAVE OUTPUTS + IMAGES
save_outputs(data, y_test, predictions, model, metrics)

print("\n✅ PIPELINE COMPLETED SUCCESSFULLY!")
print("📁 Check outputs/ and images/ folders\n")