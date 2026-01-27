import pandas as pd

# Load Dataset
df = pd.read_csv("../data/raw/house_prices.csv")

# -------------------------
# 1. Property Age Buckets
# -------------------------
def age_bucket(age):
    if age<=5:
        return "New"
    
    elif age<=15:
        return "Mid"
    
    else:
        return "Old"
    
df["Age_Bucket"] = df["Age"].apply(age_bucket)

# -------------------------
# 2. Location Encoding (Label Encoding)
# -------------------------
df["Location_Encoded"] = df["Location"].astype("category").cat.codes

# -------------------------
# 3. Interaction Feature
# -------------------------
df["Area_x_Bedrooms"] = df["Area"] * df["Bedrooms"]

# -------------------------
# 4. Price per Sqft (EDA ONLY)
# -------------------------
df["Price_per_sqft"] = df["Price"]/df["Area"]

print(df.head())