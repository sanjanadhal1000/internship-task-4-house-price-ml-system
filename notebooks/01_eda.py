"""
Dataset Overview, Initial Exploration & Data Quality Checks

==============================================================
DATASET OVERVIEW
==============================================================

Number of Rows:
- 300 observations

Number of Columns:
- 5 columns

Target Variable:
- price (House selling price)

Feature Types:
- Numerical Features:
    - area
    - bedrooms
    - bathrooms
    - age
- Categorical Features:
    - location

==============================================================
Missing Values & Data Quality
==============================================================

Missing Value Handling Strategy:

1. Numerical Features:
   - Missing values are filled using the median.
   - Reason: Median is robust to outliers and prevents distortion of data distribution.

2. Categorical Features:
   - Missing values are filled using the mode.
   - Reason: Mode preserves the most frequent category and maintains consistency.

3. Row Removal:
   - Rows are not dropped unless missing values are negligible.
   - Reason: Dataset size is limited and dropping rows may cause information loss.

4. Data Type Validation:
   - Data types are reviewed and corrected where required to ensure compatibility
     with machine learning algorithms.
"""
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# DATA LOADING
# -----------------------------
DATA_PATH = "../data/raw/house_prices.csv"
df = pd.read_csv(DATA_PATH)

# Normalize column names (best practice)
df.columns = df.columns.str.lower()

# -----------------------------
# DAY 1–2: INITIAL EXPLORATION
# -----------------------------
print("First 5 rows of the dataset:")
print(df.head())

print("\nDataset shape (rows, columns):")
print(df.shape)

print("\nDataset information:")
df.info()

print("\nStatistical summary:")
print(df.describe())

# -----------------------------
# DAY 3: MISSING VALUES & DATA QUALITY
# -----------------------------
print("\nMissing values per column (Before Handling):")
print(df.isnull().sum())

# Handle missing values
numerical_columns = df.select_dtypes(include=["int64", "float64"]).columns
categorical_columns = df.select_dtypes(include=["object"]).columns

for col in numerical_columns:
    df[col] = df[col].fillna(df[col].median())

for col in categorical_columns:
    df[col] = df[col].fillna(df[col].mode()[0])

print("\nMissing values per column (After Handling):")
print(df.isnull().sum())

# -----------------------------
# DAY 4: EXPLORATORY DATA ANALYSIS
# -----------------------------
PLOT_DIR = "docs/screenshots"
os.makedirs(PLOT_DIR, exist_ok=True)

# Price Distribution
plt.figure(figsize=(6, 4))
sns.histplot(df["price"], kde=True)
plt.title("Price Distribution")
plt.xlabel("House Price")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/price_distribution.png")
plt.close()

# Area vs Price
plt.figure(figsize=(6, 4))
sns.scatterplot(x="area", y="price", data=df)
plt.title("Area vs Price")
plt.xlabel("Area (sq ft)")
plt.ylabel("Price")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/area_vs_price.png")
plt.close()

# Bedrooms vs Price
plt.figure(figsize=(6, 4))
sns.boxplot(x="bedrooms", y="price", data=df)
plt.title("Bedrooms vs Price")
plt.xlabel("Number of Bedrooms")
plt.ylabel("Price")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/bedrooms_vs_price.png")
plt.close()

# Bathrooms vs Price
plt.figure(figsize=(6, 4))
sns.boxplot(x="bathrooms", y="price", data=df)
plt.title("Bathrooms vs Price")
plt.xlabel("Number of Bathrooms")
plt.ylabel("Price")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/bathrooms_vs_price.png")
plt.close()

# Correlation Heatmap
plt.figure(figsize=(6, 5))
corr = df[numerical_columns].corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/correlation_heatmap.png")
plt.close()

# Outlier Detection
plt.figure(figsize=(6, 4))
sns.boxplot(y=df["price"])
plt.title("Outlier Detection (Price)")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/outlier_price_detection.png")
plt.close()

# -----------------------------
# DAY 5–7: INSIGHTS & REVIEW
# (Already documented as comments/docstrings)
# -----------------------------

"""
Insights from Data (Business Understanding)

Key Observations:

    1. Price Distribution:
       - House prices are right-skewed.
       - Most properties fall in the lower-to-mid price range.
       - A small number of high-priced houses act as outliers.
    
    2. Area vs Price Relationship:
       - Area shows a strong positive correlation with price.
       - Larger houses generally have higher prices.
       - This makes area the most important numerical predictor.
    
    3. Bedrooms & Bathrooms:
       - Both features show a moderate positive relationship with price.
       - Increase in bedrooms/bathrooms increases price, but not linearly.
       - Diminishing returns are visible after certain values.
    
    4. Age of Property:
       - Older houses tend to have lower prices.
       - Newer properties command a premium in the market.
    
    5. Location Impact:
       - Location significantly affects house prices.
       - Certain locations consistently show higher average prices.
       - Location-based pricing reflects demand and accessibility.
    
    6. Outliers:
       - A few extreme values exist in area and price.
       - These may represent luxury properties.
       - Outliers should be handled carefully, not blindly removed.
    
     Business Implications:
        - Area and location are the strongest drivers of price.
        - Pricing models must account for location-based premiums.
        - Developers should focus on optimal size rather than excessive expansion.
        - Age depreciation can guide renovation and resale strategies.
"""

"""
Train–Test Split (Conceptual Explanation)

   Why do we split the data BEFORE preprocessing?

      1. Prevents Data Leakage:
         - Data leakage occurs when information from the test set
           influences the training process.
         - If preprocessing (scaling, encoding, imputation) is done
           before splitting, statistics like mean, median, or category
           frequencies are calculated using the entire dataset.
         - This gives the model unfair access to test data information.

      2. Simulates Real-World Scenario:
         - In production, the model will receive completely unseen data.
         - Preprocessing steps must be learned only from training data
           and then applied to new data.
         - Splitting first mirrors this real-world behavior.

      3. Ensures Honest Model Evaluation:
         - Evaluation metrics should reflect how the model performs
           on unseen data.
         - Leakage inflates performance metrics and gives misleading results.

      4. Best Practice in Machine Learning:
         - Always split data first.
         - Fit preprocessing steps ONLY on training data.
         - Apply the same transformations to test data using pipelines.

   Conclusion:
      Splitting the dataset before preprocessing is essential to build
      a reliable, unbiased, and production-ready machine learning model.
   """

"""
Week 1 Review & Cleanup

   Week 1 Completion Checklist:

      ✔ Dataset understood and explored
      ✔ Data types and structure verified
      ✔ Missing values checked and handled
      ✔ Exploratory Data Analysis completed
      ✔ Visual insights extracted
      ✔ Business insights documented
      ✔ Data leakage concepts understood
      ✔ Code organized and readable

   Notes:
      - No model training performed in Week 1.
      - Focus was on understanding data and problem context.
      - Dataset is now ready for feature engineering and modeling.

   Outcome:
      A clean, well-documented dataset with clear insights,
      ready for production-grade machine learning workflows.
"""
