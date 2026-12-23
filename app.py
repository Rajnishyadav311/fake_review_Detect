from flask import Flask, render_template, request, jsonify
import joblib
from datetime import datetime
import json
import os

app = Flask(__name__)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "fake_revew_model.pkl")
HISTORY_PATH = os.path.join(os.path.dirname(__file__), "history.json")
model = joblib.load(MODEL_PATH)


def read_history():
    if not os.path.exists(HISTORY_PATH):
        return []
    try:
        with open(HISTORY_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return []


def save_history(items):
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(items[:100], f, ensure_ascii=False, indent=2)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    review = str(data.get("review", "")).strip()
    if not review:
        return jsonify({"error": "Please enter a review first."}), 400

    prediction = model.predict([review])[0]
    probabilities = model.predict_proba([review])[0]
    classes = list(model.classes_)
    probability_map = {str(label): float(probabilities[i]) for i, label in enumerate(classes)}
    confidence = probability_map.get(str(prediction), 0.0) * 100

    result = {
        "review": review,
        "label": str(prediction),
        "classification": "Computer Generated" if prediction == "CG" else "Original",
        "description": "Potentially fake / computer-generated review" if prediction == "CG" else "Predicted as an original review",
        "confidence": round(confidence, 2),
        "cg_probability": round(probability_map.get("CG", 0.0) * 100, 2),
        "or_probability": round(probability_map.get("OR", 0.0) * 100, 2),
        "created_at": datetime.now().strftime("%d %b %Y, %I:%M %p")
    }
    history = read_history()
    history.insert(0, result)
    save_history(history)
    return jsonify(result)


@app.route("/api/history")
def history():
    items = read_history()
    total = len(items)
    cg = sum(1 for item in items if item.get("label") == "CG")
    original = total - cg
    return jsonify({"items": items[:30], "total": total, "cg": cg, "original": original})


if __name__ == "__main__":
    app.run(debug=True)
