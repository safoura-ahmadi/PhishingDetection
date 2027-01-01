
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
# ==========================================
# 1. Load dataset
# ==========================================

df = pd.read_csv("data/raw/Phishing_Email.csv")

print("Original dataset shape:", df.shape)


# ==========================================
# 2. Clean dataset
# ==========================================

# Remove unnecessary column
df = df.drop(columns=["Unnamed: 0"])

# Remove rows with missing email texts
df = df.dropna(subset=["Email Text"])

# Remove empty email texts
df["Email Text"] = df["Email Text"].str.strip()
df = df[df["Email Text"] != ""]

# Reset indexes
df = df.reset_index(drop=True)

print("\nCleaned dataset shape:", df.shape)


# ==========================================
# 3. Encode email labels
# ==========================================

df["Email Type"] = df["Email Type"].map({
    "Safe Email": 0,
    "Phishing Email": 1
})

print("\nEncoded email types:")
print(df["Email Type"].value_counts())


# ==========================================
# 4. Save cleaned dataset
# ==========================================

df.to_csv("data/cleaned_dataset.csv", index=False)

print("\nCleaned dataset saved successfully!")


# ==========================================
# 5. Split dataset into training and testing
# ==========================================

X = df["Email Text"]
y = df["Email Type"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining data size:", len(X_train))
print("Testing data size:", len(X_test))
# ==========================================
# 6. Convert email texts into numerical data
# ==========================================

vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words="english"
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("\nTF-IDF conversion completed!")

print("Training data shape:", X_train_tfidf.shape)
print("Testing data shape:", X_test_tfidf.shape)

# ==========================================
# 7. Train machine learning model
# ==========================================

model = LogisticRegression(max_iter=1000)

model.fit(X_train_tfidf, y_train)

print("\nModel training completed successfully!")
# ==========================================
# 8. Evaluate machine learning model
# ==========================================

y_pred = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Safe Email", "Phishing Email"]
))