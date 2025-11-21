import os
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import joblib

app = Flask(__name__)
CORS(app)

model = joblib.load("fake_news_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

def predict_news(text):
    tfidf_text = vectorizer.transform([text])
    pred = model.predict(tfidf_text)[0]
    return "Real News" if pred == 1 else "Fake News"

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    if not data or "text" not in data:
        return jsonify({"error": "No text provided"}), 400

    news_text = data["text"]
    result = {"prediction": predict_news(news_text)}

    print("Input:", news_text)
    print("Prediction:", result["prediction"])

    return jsonify(result)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
