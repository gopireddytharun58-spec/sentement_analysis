import pandas as pd
import nltk
import pickle
import re
import os

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download required NLTK data
nltk.download('stopwords')
nltk.download('wordnet')

# ----------------------------
# LOAD DATA
# ----------------------------
df = pd.read_csv("data.csv")

print("Columns:", df.columns)

df = df[['Review_Text', 'Reviewer_Rating']]
df.dropna(inplace=True)

# ----------------------------
# CREATE SENTIMENT LABEL
# ----------------------------
def rating_to_sentiment(rating):
    if rating >= 4:
        return 1  # Positive
    else:
        return 0  # Negative (1,2,3)

df['Sentiment'] = df['Reviewer_Rating'].apply(rating_to_sentiment)

print("\nClass Distribution:")
print(df['Sentiment'].value_counts())

# ----------------------------
# TEXT PREPROCESSING
# ----------------------------
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    words = text.split()
    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words
    ]
    return " ".join(words)

df['Clean_Text'] = df['Review_Text'].apply(preprocess)

# ----------------------------
# FEATURE EXTRACTION
# ----------------------------
X = df['Clean_Text']
y = df['Sentiment']

vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(X)

# ----------------------------
# TRAIN TEST SPLIT
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y  # VERY IMPORTANT for balance
)

# ----------------------------
# MODEL TRAINING (FIXED)
# ----------------------------
model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000
)

model.fit(X_train, y_train)

# ----------------------------
# EVALUATION
# ----------------------------
y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

print("Unique Predictions:", set(y_pred))

# ----------------------------
# SAVE MODEL
# ----------------------------
os.makedirs("models", exist_ok=True)

with open("models/sentiment_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("models/tfidf_vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("\nModel and Vectorizer saved successfully!")