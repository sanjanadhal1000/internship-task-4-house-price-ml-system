"""
Model Selection Rationale:

1. Linear Regression:
   - Simple baseline
   - Highly interpretable

2. Random Forest:
   - Captures non-linear relationships
   - Robust to outliers
   - Handles feature interactions automatically

3. Gradient Boosting:
   - Strong predictive performance
   - Sequential error correction
   - Common in real-world production systems
"""

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor


def train_models(X_train, y_train):
    """
    Train multiple ML models and return them in a dictionary
    """

    models = {}

    # 1️⃣ Linear Regression (Baseline)
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    models["Linear Regression"] = lr

    # 2️⃣ Random Forest
    rf = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )
    rf.fit(X_train, y_train)
    models["Random Forest"] = rf

    # 3️⃣ Gradient Boosting
    gb = GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.1,
        random_state=42
    )
    gb.fit(X_train, y_train)
    models["Gradient Boosting"] = gb

    return models
