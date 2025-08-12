import pickle
from flask import Flask, request, render_template
import re
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer

# Download stopwords
nltk.download("stopwords")

# Load trained model and vectorizer
model = pickle.load(open("fake_news_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

app = Flask(__name__)

def preprocess_text(text):
    text = re.sub(r'\W', ' ', text)
    text = text.lower()
    text = text.split()
    text = [word for word in text if word not in stopwords.words("english")]
    return " ".join(text)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if request.method == "POST":
        news_text = request.form["news"]
        preprocessed_text = preprocess_text(news_text)
        tfidf_text = vectorizer.transform([preprocessed_text])
        prediction = model.predict(tfidf_text)

        result = "Real News" if prediction[0] == 1 else "Fake News"
        return render_template("index.html", prediction=result)

if __name__ == "__main__":
    app.run(debug=True)
