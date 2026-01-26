import pandas as pd

import sys
import os

# Absolute path to project root
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# ✅ ADD THIS LINE (MOST IMPORTANT)
sys.path.append(BASE_DIR)

# Correct data path
DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "house_prices.csv")

# Load dataset
df = pd.read_csv(DATA_PATH)
from src.data_preprocessing import preprocess_data

def test_preprocess_output_shapes():
    # Dummy data
    df = pd.DataFrame({
        "Area": [1000, 1500],
        "Bedrooms": [2, 3],
        "Bathrooms": [2, 2],
        "Age": [5, 10],
        "Location": ["A", "B"],
        "Price": [5000000, 7500000]
    })

    X_train, X_test, y_train, y_test = preprocess_data(df)

    # Assertions
    assert X_train.shape[0] > 0
    assert X_test.shape[0] > 0
    assert len(X_train.columns) > 0
