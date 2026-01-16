Business Problem Statement
----------------------------

Objective: 
    - Predict house prices based on property features to assist buyers, sellers, and real-estate companies in pricing decisions.

Business Value:
    - Prevent under/over-pricing
    - Faster decision-making
    - Data-driven valuation

# House Price Prediction – Machine Learning System

## 📌 Project Overview
This project builds an end-to-end machine learning system to predict
house prices based on property features. The goal is to demonstrate
a complete ML workflow from data understanding to deployment readiness.

## 📊 Dataset
- Source: Provided house price dataset
- Rows: 300
- Columns: 5
- Target Variable: Price

## Project Roadmap

- Week 1: Exploratory Data Analysis (EDA) ✅
- Week 2: Feature Engineering
- Week 3: Model Training
- Week 4: Model Evaluation
- Week 5: Model Deployment (Flask)
- Week 6: Testing & Final Cleanup

## 🧠 Week 1 Progress
- Dataset exploration and understanding
- Data quality checks and missing value handling
- Exploratory Data Analysis (EDA)
- Business insights extraction
- Machine learning best practices (data leakage prevention)

## 🛠️ Tools & Technologies
- Python
- Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn
- VS Code

## 📁 Project Structure

internship-task-4-house-price-ml-system/
│
├── app/                                Flask application files for model deployment
│   ├── app.py
│   └── templates/
│       └── index.html
│
├── data/                               Raw and processed datasets
│   ├── raw/
│   │   └── house_prices.csv
│   └── processed/
│
├── docs/
│   └── screenshots/                    Visual outputs and analysis results
│       ├── Before.png
│       ├── After.png
│       ├── area_vs_price.png
│       ├── bathrooms_vs_price.png
│       ├── bedrooms_vs_price.png
│       ├── correlation_heatmap.png
│       ├── Dataset Overview and Description.png
│       ├── outlier_price_detection.png
│       └── price_distribution.png
│
├── models/                              Saved trained models
│
├── notebooks/                           Data analysis and experimentation scripts
│   ├── 01_eda.py
│   ├── 02_feature_engineering.py
│   └── 03_modeling.py
│
├── src/                                 Core pipeline scripts for preprocessing, training, and inference
│   ├── data_preprocessing.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   └── model_inference.py
│
├── tests/                               Unit and integration tests
│
├── README.md                            Project documentation
└── requirements.txt                     Python dependencies
