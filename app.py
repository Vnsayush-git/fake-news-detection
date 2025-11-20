from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import joblib

app = Flask(__name__)
CORS(app)  # allow frontend to access backend

# Load trained ML model and TF-IDF vectorizer
model = joblib.load("fake_news_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")


# ---------------- Helper function ----------------
def predict_news(text):
    tfidf_text = vectorizer.transform([text])
    pred = model.predict(tfidf_text)[0]
    return "Real News" if pred == 1 else "Fake News"


# ---------------- Web page route ----------------
@app.route('/')
def home():
    return render_template('index.html')


# ---------------- API route ----------------
@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    if not data or "text" not in data:
        return jsonify({"error": "No text provided"}), 400

    news_text = data["text"]

    # Use the helper function for consistency
    result = {
        "prediction": predict_news(news_text)
    }

    # Print to console for debugging/logging
    print(f"Input text: {news_text}")
    print(f"Prediction result: {result['prediction']}")

    return jsonify(result)


if __name__ == "__main__":
    # Example test run in console
    print(predict_news("mars have life"))
    app.run(debug=True)
