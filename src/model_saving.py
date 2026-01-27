import pickle
from datetime import datetime
import os

def save_model(model, X_columns, metrics, model_name="house_price_model_v1.pkl"):
    """
    Saves trained model with metadata
    """
    os.makedirs("models", exist_ok=True)

    model_metadata = {
        "model": model,
        "algorithm": model.__class__.__name__,
        "date": datetime.now().strftime("%Y-%m-%d"),
        "metrics": metrics,
        "features_used": list(X_columns)
    }

    model_path = f"models/{model_name}"

    with open(model_path, "wb") as file:
        pickle.dump(model_metadata, file)

    print(f"✅ Model saved at {model_path}")
