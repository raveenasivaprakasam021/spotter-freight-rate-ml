import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("data/train_test.csv")

# Convert date column
df["date"] = pd.to_datetime(df["date"], errors="coerce")

# 1. Date analysis
print("\n========== DATE ANALYSIS ==========")

print("Minimum Date:", df["date"].min())
print("Maximum Date:", df["date"].max())

print("\nRecords by Year:")
print(df["date"].dt.year.value_counts().sort_index())

print("\nRecords by Month:")
print(df["date"].dt.month.value_counts().sort_index())

# 2. Target variable analysis
print("\n========== POSTED RATE ANALYSIS ==========")

print(df["posted_rate"].describe())

# 3. Outlier detection using IQR
Q1 = df["posted_rate"].quantile(0.25)
Q3 = df["posted_rate"].quantile(0.75)

IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

outliers = df[
    (df["posted_rate"] < lower) |
    (df["posted_rate"] > upper)
]

print("\n========== OUTLIER ANALYSIS ==========")

print("Lower Limit:", lower)
print("Upper Limit:", upper)
print("Number of Outliers:", len(outliers))

# 4. Equipment analysis
print("\n========== EQUIPMENT ANALYSIS ==========")

print(df["equipment"].value_counts())

# 5. Pickup locations
print("\n========== TOP PICKUP LOCATIONS ==========")

print(df["pickup"].value_counts().head(10))

# 6. Delivery locations
print("\n========== TOP DELIVERY LOCATIONS ==========")

print(df["delivery"].value_counts().head(10))

# 7. Validation dataset inspection
validation = pd.read_csv("data/validation.csv")

print("\n========== VALIDATION DATASET ==========")

print("Shape:", validation.shape)

print("\nColumns:")
print(validation.columns.tolist())

print("\nMissing Values:")
print(validation.isnull().sum())

# 8. Check template
template = pd.read_csv(
    "data/validation_predictions_template.csv"
)

print("\n========== PREDICTION TEMPLATE ==========")

print("Shape:", template.shape)
print("Columns:", template.columns.tolist())

print("\nANALYSIS COMPLETED!")