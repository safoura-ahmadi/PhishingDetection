import pandas as pd

# Load dataset
df = pd.read_csv("data/raw/Phishing_Email.csv")

# Show dataset information
print("Dataset loaded successfully!")

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())

print("\nMissing values:")
print(df.isnull().sum())

print("\nEmail types:")
print(df["Email Type"].value_counts())