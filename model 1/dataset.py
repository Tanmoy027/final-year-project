import pandas as pd

# Load dataset
df = pd.read_csv(r"D:\varsity\8th semester\model 1\merged\all_laws.csv")

# 1. Check shape
print("Dataset Shape:", df.shape)
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

# 2. Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# 3. Missing-value percentage
print("\nMissing Value Percentage:")
print((df.isnull().sum() / len(df) * 100).round(2))

# 4. Total missing values
print("\nTotal Missing Values:", df.isnull().sum().sum())