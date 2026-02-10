import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import pickle

# Load dataset
df = pd.read_csv("C://Users/ganes/Desktop/Smart_Municipality_App/ServreqPitt.csv/ServreqPitt.csv", low_memory=False)

# Keep useful columns (this dataset uses `REQUEST_TYPE` instead of `Complaint Type`/`Descriptor`)
df = df[["REQUEST_TYPE"]].dropna()

# Create label: Water Issue = 1, Others = 0
df["label"] = df["REQUEST_TYPE"].str.contains(
    "Water|Leak|Pipe", case=False, na=False).astype(int)

X = df["REQUEST_TYPE"]
y = df["label"]

# Convert text to numbers
vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
X_vec = vectorizer.fit_transform(X)

# Train model
model = LogisticRegression()
model.fit(X_vec, y)

# Save model & vectorizer
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("✅ Model trained using Kaggle dataset")
