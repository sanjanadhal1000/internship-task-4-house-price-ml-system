import pickle
import pandas as pd

MODEL_PATH = "models/house_price_model_v1.pkl"

with open(MODEL_PATH, "rb") as f:
    model_data = pickle.load(f)

# Convert features to table
features_df = pd.DataFrame({
    "Feature Index": range(1, len(model_data["features_used"]) + 1),
    "Feature Name": model_data["features_used"]
})

print("\n📊 MODEL METADATA")
print("----------------")
print("Algorithm:", model_data["algorithm"])
print("Date:", model_data["date"])
print("Metrics:", model_data["metrics"])

print("\n🧾 FEATURES USED FOR TRAINING")
print(features_df)
