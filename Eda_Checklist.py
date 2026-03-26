# Importing required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------
# Creating the dataset
# -------------------------------
np.random.seed(42)

n = 200

data = {
    "order_id": range(1001, 1001 + n),
    "city": np.random.choice(["Mumbai", "Delhi", "Bangalore", "Chennai"], size=n),
    "category": np.random.choice(["Electronics", "Clothing", "Groceries", "Furniture"], size=n),
    "order_value": np.random.randint(200, 5000, size=n).astype(float),
    "delivery_days": np.random.randint(1, 15, size=n).astype(float),
    "rating": np.random.choice([1, 2, 3, 4, 5, None], size=n)
}

# Adding some missing values manually
missing_order = np.random.choice(n, 15, replace=False)
missing_delivery = np.random.choice(n, 10, replace=False)

data["order_value"][missing_order] = np.nan
data["delivery_days"][missing_delivery] = np.nan

# Adding a couple of extreme values (outliers)
data["order_value"][5] = 95000
data["order_value"][88] = 87000

# Creating DataFrame
df = pd.DataFrame(data)

# Quick look at the data
print("Shape:", df.shape)
print("\nFirst 5 rows:\n", df.head())


# -------------------------------
# Task 1: Understanding the data
# -------------------------------

# Checking data types
print("\nData Types:\n")
print(df.dtypes)

# Checking missing values
print("\nMissing values in each column:\n")
missing = df.isnull().sum()
print(missing)

# Percentage of missing values
print("\nPercentage of missing values:\n")
missing_percent = (missing / len(df)) * 100
print(missing_percent.round(2))


# -------------------------------
# Task 2: Summary + Visualization
# -------------------------------

# Summary statistics
print("\nSummary Statistics:\n")
print(df.describe())

# Histogram for order value
plt.figure(figsize=(8, 5))
sns.histplot(df["order_value"], bins=30, kde=True)

plt.title("Distribution of Order Value")
plt.xlabel("Order Value")
plt.ylabel("Frequency")

plt.show()

# Boxplot for delivery days
plt.figure(figsize=(8, 5))
sns.boxplot(x=df["delivery_days"])

plt.title("Delivery Days Spread")
plt.xlabel("Delivery Days")

plt.show()


# -------------------------------
# Task 3: Correlation Analysis
# -------------------------------

# Correlation matrix
corr = df.corr(numeric_only=True)
print("\nCorrelation Matrix:\n")
print(corr)

# Heatmap
plt.figure(figsize=(8, 5))
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")

plt.title("Correlation Heatmap")

plt.show()