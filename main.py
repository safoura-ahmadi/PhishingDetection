import pandas as pd

# Load dataset
df = pd.read_csv("data/raw/Phishing_Email.csv")

print("Original dataset shape:", df.shape)

# Remove unnecessary column
df = df.drop(columns=["Unnamed: 0"])

# Remove rows with missing email text
df = df.dropna(subset=["Email Text"])

# Remove empty email texts
df["Email Text"] = df["Email Text"].str.strip()
df = df[df["Email Text"] != ""]

# Reset row indexes
df = df.reset_index(drop=True)

print("\nCleaned dataset shape:", df.shape)

print("\nMissing values:")
print(df.isnull().sum())

print("\nEmail types:")
print(df["Email Type"].value_counts())

print("\nFirst 5 rows:")
print(df.head())