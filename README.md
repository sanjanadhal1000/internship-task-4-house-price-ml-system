📌 Project Overview

    This project builds an end-to-end Machine Learning system to predict house prices based on property features such as area, number of bedrooms, bathrooms, location, and property age.
    The system follows industry-standard ML workflow, from data exploration to deployment, with emphasis on interpretability, evaluation, and reliability.

💼 Business Problem

    - Real estate pricing is influenced by multiple factors, and incorrect pricing can lead to:
    - Loss of potential buyers (overpricing)
    - Financial loss (underpricing)
    - Poor decision-making for investors and sellers

Objective:
    Develop a predictive model that estimates house prices accurately and reliably to support data-driven real estate decisions.

📊 Dataset Description

    Source: CSV dataset (house_prices.csv)
    Target Variable: Price

    Features include:

        - Area (square feet)
        - Bedrooms
        - Bathrooms
        - Location
        - Property Age

    Data Characteristics:

    - Mix of numerical and categorical features
    - Missing values handled using statistical imputation
    - Presence of outliers in price distribution

🔄 ML Workflow

    - Data loading & validation
    - Exploratory Data Analysis (EDA)
    - Data preprocessing
    - Feature engineering
    - Train–test split
    - Model training
    - Model evaluation
    - Model selection
    - Model saving with metadata
    - Deployment via Flask web app
    - Testing & validation

🧠 Feature Engineering

The following engineered features were created to enhance predictive performance:

    - Price per square foot
    - Property age buckets (new / mid / old)
    - Location encoding
    - Interaction features (e.g., Area × Bedrooms)
    - Feature engineering logic is implemented in:
    
         src/data_preprocessing.py

🤖 Model Comparison

The following models were trained and compared:

     Model	                                                        Description
Linear Regression	                                               Baseline model
Random Forest Regressor	                                        Non-linear ensemble model
Gradient Boosting Regressor	                                     Boosted tree-based model

Purpose of baseline:
    To establish a performance reference and justify the use of more complex models.

📐 Evaluation Metrics

Models were evaluated using:

    - MAE (Mean Absolute Error)
    - RMSE (Root Mean Squared Error)
    - R² Score
    - Cross-Validation Score

    Evaluation logic is implemented in:

        src/model_evaluation.py


Train vs Test performance was analyzed to check for overfitting.

🔍 Feature Importance & Explainability

Random Forest feature importance was used to identify key drivers of price.

SHAP values (bonus) were explored for model explainability.

Key Insights:

Area is the most influential feature.

Location significantly affects pricing.

Bathrooms often contribute more to price than bedrooms.

Business Meaning:
Buyers value space and location more than sheer room count.

🚀 Deployment Guide

The trained model is deployed using Flask.

Run the app:
python app/app.py


App runs locally at:

http://127.0.0.1:5000

🔌 API Usage (Web App)

Inputs:

Area

Bedrooms

Bathrooms

Location

Property Age

Output:

Predicted house price

Includes:

Input validation

Missing value handling

Out-of-range checks

🧪 Testing

Basic tests implemented using pytest to validate:

Data preprocessing

Prediction pipeline

Invalid input handling

Model loading

All tests pass successfully.

⚠️ Limitations

Dataset size is limited

Location encoding is simplified

External market factors (interest rates, demand) not included

Model trained on static historical data

🔮 Future Improvements

Add real-time market data

Use advanced encodings for location

Hyperparameter tuning

Deploy using Docker / cloud services

Add user authentication for the web app

📁 Project Structure
internship-task-4-house-price-ml-system/
│
├── app/                # Flask web application
├── data/
│   └── raw/            # Raw dataset
├── docs/
│   └── screenshots/   # EDA & result visuals
├── models/             # Saved trained models
├── notebooks/          # Experimentation & analysis
├── src/                # Core ML logic
├── tests/              # Unit tests
└── README.md

🏁 Final Note

This project demonstrates end-to-end ML system design, not just model training, with focus on engineering practices, evaluation, explainability, and deployment.
