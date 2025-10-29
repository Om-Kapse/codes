import pandas as pd
import numpy as np

# Create a sample dataset with issues
data = {
    "Name": ["Alice", "Bob", "Charlie", "David", "Bob"],
    "Age": [25, np.nan, 30, 29, 25],
    "Salary": ["50000", "60000", "?", "55000", "60000"],
    "City": ["New York", "London", None, "Mumbai", "London"]
}

df = pd.DataFrame(data)

print("\n----- Original Data -----")
print(df)

# 1️⃣ Replace invalid values in Salary with NaN
df["Salary"] = pd.to_numeric(df["Salary"], errors="coerce")

# 2️⃣ Fill Missing values
df["Age"].fillna(df["Age"].mean(), inplace=True)
df["City"].fillna("Unknown", inplace=True)

# 3️⃣ Remove duplicates
df.drop_duplicates(inplace=True)

# 4️⃣ Convert data types
df["Salary"] = df["Salary"].astype(float)

# 5️⃣ Rename columns for clarity
df.rename(columns={"Salary": "Monthly_Salary"}, inplace=True)

# 6️⃣ Remove outliers using a condition (example: Age > 18)
df = df[df["Age"] > 18]

print("\n----- Cleaned Data -----")
print(df)
