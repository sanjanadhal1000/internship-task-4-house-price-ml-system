import pandas as pd
import sys
import os

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.model_training import train_and_compare_models

# Load dataset
df = pd.read_csv("../data/raw/house_prices.csv")

# Train and compare models
results = train_and_compare_models(df)

print("\nMODEL COMPARISON RESULTS")
print(results)
