import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import pickle


# Load dataset
true_news = pd.read_csv(r"C:\Users\Admin\fake_news_app\True.csv",nrows=50)
fake_news = pd.read_csv(r"C:\Users\Admin\fake_news_app\Fake.csv",nrows=50)

# Add labels
true_news["label"] = 1  # Real
fake_news["label"] = 0  # Fake

# Merge datasets
data = pd.concat([true_news, fake_news], axis=0)

# Preprocessing function
def preprocess_text(text):
    text = re.sub(r'\W', ' ', text)  # Remove special characters
    text = text.lower()  # Convert to lowercase
    text = text.split()  # Tokenization
    text = [word for word in text if word not in stopwords.words("english")]  # Remove stopwords
    return " ".join(text)

# Apply preprocessing
data["text"] = data["text"].apply(preprocess_text)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(data["text"], data["label"], test_size=0.2, random_state=42)

# Convert text to TF-IDF features
vectorizer = TfidfVectorizer(max_features=5000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Train model
model = LogisticRegression()
model.fit(X_train_tfidf, y_train)

# Evaluate model
y_pred = model.predict(X_test_tfidf)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy * 100:.2f}%")

# Save model and vectorizer
pickle.dump(model, open("fake_news_model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))
