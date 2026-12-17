import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create plots folder
os.makedirs("plots", exist_ok=True)

# Load dataset
df = pd.read_csv("data/train_test.csv")

# Set display options
pd.set_option("display.max_columns", None)

# 1. Dataset information
print("\n========== DATASET INFORMATION ==========")
print(df.info())

# 2. Missing values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# 3. Numerical columns
print("\n========== NUMERICAL SUMMARY ==========")
print(df.describe())

# 4. Categorical columns
print("\n========== CATEGORICAL SUMMARY ==========")

categorical_columns = df.select_dtypes(
    include="object"
).columns

for col in categorical_columns:
    print(f"\n{col}")
    print(df[col].value_counts().head(10))

# 5. Target variable distribution
plt.figure(figsize=(10, 5))

sns.histplot(
    df["posted_rate"],
    bins=50,
    kde=True
)

plt.title("Distribution of Posted Rate")
plt.xlabel("Posted Rate")
plt.ylabel("Frequency")

plt.savefig("plots/posted_rate_distribution.png")
plt.show()

# 6. Target variable boxplot
plt.figure(figsize=(10, 5))

sns.boxplot(x=df["posted_rate"])

plt.title("Posted Rate - Outlier Analysis")

plt.savefig("plots/posted_rate_boxplot.png")
plt.show()

# 7. Missing value visualization
plt.figure(figsize=(10, 5))

sns.heatmap(
    df.isnull(),
    cbar=False,
    yticklabels=False
)

plt.title("Missing Values")

plt.savefig("plots/missing_values.png")
plt.show()

# 8. Correlation heatmap
numeric_df = df.select_dtypes(include=np.number)

plt.figure(figsize=(12, 8))

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Feature Correlation Heatmap")

plt.savefig("plots/correlation_heatmap.png")
plt.show()

# 9. Date analysis
df["date"] = pd.to_datetime(
    df["date"],
    errors="coerce"
)

print("\n========== DATE INFORMATION ==========")
print("Minimum Date:", df["date"].min())
print("Maximum Date:", df["date"].max())

print("\nEDA COMPLETED SUCCESSFULLY!")