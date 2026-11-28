import joblib
from flask import Flask, jsonify, request
from flask_cors import CORS
from werkzeug.exceptions import BadRequest

from src.explain import explain_single_prediction

app = Flask(__name__)
CORS(app)

MODEL_PATH = "models/best_model.joblib"
TREE_MODEL_PATH = "models/best_tree_model.joblib"

_model = None
_tree_model = None


def get_models():
    global _model, _tree_model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    if _tree_model is None:
        _tree_model = joblib.load(TREE_MODEL_PATH)
    return _model, _tree_model


@app.errorhandler(BadRequest)
def handle_bad_request(e):
    return jsonify({"error": "Malformed JSON payload."}), 400


@app.errorhandler(404)
def handle_404(e):
    return jsonify({"error": "Endpoint not found."}), 404


@app.errorhandler(405)
def handle_405(e):
    return jsonify({"error": "Method not allowed."}), 405


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200


@app.route("/predict", methods=["POST"])
def predict():
    if not request.is_json:
        return jsonify({"error": "Content-Type must be application/json."}), 400

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or "text" not in payload:
        return jsonify({"error": "JSON body must contain a 'text' field."}), 400

    text = payload["text"]
    if not isinstance(text, str) or len(text.strip()) < 5:
        return jsonify({"error": "'text' must be a non-empty string (at least 5 characters)."}), 400

    model, tree_model = get_models()
    proba_real = float(model.predict_proba([text])[0][1])
    credibility_score = round(proba_real * 100.0, 2)
    label = "Real" if proba_real >= 0.5 else "Fake"
    top_features = explain_single_prediction(tree_model, text, top_n=10)

    return jsonify({
        "label": label,
        "credibility_score": credibility_score,
        "probability_real": round(proba_real, 4),
        "top_features": top_features,
    }), 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
