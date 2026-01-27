import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score 
# train_test_split - prevents data leakage
# cross_val_score - evaluates model stability

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
# Computes average absolute error, relative mean squared error which penalizes large errors, and explained variance.

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

from src.data_preprocessing import preprocess_data 
# Ensures same preprocessing for all models, prevents train-test inconsistency

def evaluate_model(model, X_train, X_test, y_train, y_test):
    # Evaluate a model on train and test data, enable overfitting detection

    # Predictions - Compare how well model learns vs generalizes.
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    metrics = {
        "Train_MAE": round(mean_absolute_error(y_train, y_train_pred),2),
        "Test_MAE": round((mean_absolute_error(y_test, y_test_pred)),2),
        "Train_RMSE": round((mean_squared_error(y_train, y_train_pred)**0.5),2), # Penalize large mistakes
        "Test_RMSE": round((mean_squared_error(y_test, y_test_pred)**0.5),2),
        "Train_R2": round(r2_score(y_train, y_train_pred),2), # Explains model variance.
        "Test_R2": round(r2_score(y_test, y_test_pred),2)
    }

    return metrics # Enables reuse for all models.

def cross_validate_model(model, X, y):
    # Perform Cross Validation using R2 Score, checks model stability across multiple folds.

    cv_scores = cross_val_score(model, X, y, cv=5, scoring="r2") 
    # Trains model 5 times on different splits, avoids lucky/unlucky test splits.

    return cv_scores.mean(), cv_scores.std()
    # mean- expected performance, std - stability.

def evaluate_all_models(df):
    # Train and evaluate multiple models using overfitting check.

    X, y = preprocess_data(df) # Centralized feature engineering, consistent features.

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, random_state=42)
    }

    results = []

    for name, model in models.items():
        model.fit(X_train, y_train) # Model to be trained before evaluation

        metrics = evaluate_model(model, X_train, X_test, y_train, y_test)

        cv_mean, cv_std = cross_validate_model(model, X, y) # Validates model generalization.

        metrics["Model"] = name
        metrics["CV_R2_Mean"] = cv_mean
        metrics["CV_R2_Std"] = cv_std

        results.append(metrics)

    results_df = pd.DataFrame(results)

    # Reordering columns for readability
    results_df = results_df[
        [
            "Model",
            "Train_MAE","Test_MAE",
            "Train_RMSE","Test_RMSE",
            "Train_R2","Test_R2",
            "CV_R2_Mean","CV_R2_Std"
        ]
    ]

    return results