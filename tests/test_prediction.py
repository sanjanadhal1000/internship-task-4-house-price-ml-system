import pickle
import pandas as pd

def test_model_prediction():
    with open("models/house_price_model_v1.pkl", "rb") as f:
        model_data = pickle.load(f)

    model = model_data["model"]
    features = model_data["features_used"]

    # Create dummy input
    input_df = pd.DataFrame([[0]*len(features)], columns=features)
    input_df["Area"] = 1200
    input_df["Bedrooms"] = 2
    input_df["Bathrooms"] = 2
    input_df["Age"] = 5

    # Activate one location feature
    for col in features:
        if col.startswith("Location_"):
            input_df[col] = 1
            break

    prediction = model.predict(input_df)[0]

    assert prediction > 0
