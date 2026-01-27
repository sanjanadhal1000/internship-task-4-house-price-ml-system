# Random Forest Feature Importance

import pandas as pd
import sys
import os
import matplotlib.pyplot as plt
import shap                     # Explains how each feature pushes predictions up and down.

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__),"..")))

from src.data_preprocessing import preprocess_data
from sklearn.ensemble import RandomForestRegressor

# Load data
df = pd.read_csv("../data/raw/house_prices.csv")

# Preprocess
X, y = preprocess_data(df)

# Train Random Forest
rf = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)
rf.fit(X, y)

# Feature importance
importances = rf.feature_importances_

feature_importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importances
}).sort_values(by="Importance", ascending=False)

print(feature_importance_df)

# Plot
plt.figure(figsize=(8, 5))
plt.barh(
    feature_importance_df["Feature"],
    feature_importance_df["Importance"]
)
plt.gca().invert_yaxis()
plt.title("Feature Importance - Random Forest")
plt.xlabel("Importance Score")

plt.tight_layout()
plt.savefig("../docs/screenshots/feature_importance_random_forest.png")
plt.close()

# Create SHAP explainer
explainer = shap.Explainer(rf, X)
shap_values = explainer(X)

# SHAP summary plot
shap.summary_plot(
    shap_values,
    X,
    show=False
)

plt.tight_layout()
plt.savefig("../docs/screenshots/shap_summary_plot.png")
plt.close()
