"""
Why Linear Regression?

- Simple and interpretable baseline
- Helps measure improvement when using advanced models
- Easy to debug and explain to non-technical stakeholders
"""
import sys
import os

# Add project root to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.data_preprocessing import preprocess_data

# Load Dataset
df = pd.read_csv("../data/raw/house_prices.csv")

# Preprocess Data
X, y = preprocess_data(df)

# Train-test-split (before any scaling or modeling)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -------------------------
# Baseline Model
# -------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# -------------------------
# Evaluation Metrics
# -------------------------
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse**0.5
r2 = r2_score(y_test, y_pred)

print("Baseline Model: Linear Regression")
print(f"\nMean Absolute Error: {mae:.2f}")
print(f"\nMean Squared Error: {mse:.2f}")
print(f"\nR²: {r2:.2f}")