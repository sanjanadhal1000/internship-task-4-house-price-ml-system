import pandas as pd
import sys
import os
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__),"..")))

from src.model_evaluation import evaluate_all_models

df = pd.read_csv("../data/raw/house_prices.csv")

results = evaluate_all_models(df)

results_df = pd.DataFrame(results)

print("\nMODEL EVALUATION AND OVERFITTING CHECK")
print(results_df)


def evaluate_model(model, X_train, X_test, y_train, y_test):
    train_preds = model.predict(X_train)
    test_preds = model.predict(X_test)

    metrics = {
        "Train MAE": mean_absolute_error(y_train, train_preds),
        "Test MAE": mean_absolute_error(y_test, test_preds),
        "Train RMSE": np.sqrt(mean_squared_error(y_train, train_preds)),
        "Test RMSE": np.sqrt(mean_squared_error(y_test, test_preds)),
        "Train R2": r2_score(y_train, train_preds),
        "Test R2": r2_score(y_test, test_preds)
    }

    return metrics
