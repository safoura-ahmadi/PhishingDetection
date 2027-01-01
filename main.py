import pandas as pd

# 1. Load dataset
df = pd.read_csv("data/raw/Phishing_Email.csv")

print("Original dataset shape:", df.shape)

# 2. Remove unnecessary column
df = df.drop(columns=["Unnamed: 0"])

# 3. Remove missing email texts
df = df.dropna(subset=["Email Text"])

# 4. Remove empty email texts
df["Email Text"] = df["Email Text"].str.strip()
df = df[df["Email Text"] != ""]

# 5. Reset indexes
df = df.reset_index(drop=True)

print("\nCleaned dataset shape:", df.shape)

# 6. Convert labels to numbers
df["Email Type"] = df["Email Type"].map({
    "Safe Email": 0,
    "Phishing Email": 1
})

# 7. Show results
print("\nEncoded email types:")
print(df["Email Type"].value_counts())

print("\nFirst 5 rows:")
print(df.head())

print("\nUnique labels:")
print(df["Email Type"].unique())
# Save cleaned dataset
df.to_csv("data/cleaned_dataset.csv", index=False)

print("\nCleaned dataset saved successfully!")