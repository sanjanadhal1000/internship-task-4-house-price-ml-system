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
from src.model_training import train_models
from src.model_evaluation import evaluate_model
from src.model_saving import save_model

# Preprocess
X_train, X_test, y_train, y_test = preprocess_data(df)

# Train
models = train_models(X_train, y_train)

# Select best model (example: Random Forest)
best_model = models["Random Forest"]

# Evaluate
metrics = evaluate_model(best_model, X_train, X_test, y_train, y_test)

# Save
save_model(
    model=best_model,
    X_columns=X_train.columns,
    metrics=metrics
)
