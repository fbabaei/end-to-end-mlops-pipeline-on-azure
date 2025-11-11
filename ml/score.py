# ml/score.py
import joblib
import json
import numpy as np
from flask import Flask, request, jsonify

model = joblib.load("model/model.joblib")
app = Flask(__name__)

@app.route("/predict", methods=["POST"])
def predict():
    payload = request.json
    X = np.array(payload["instances"])
    preds = model.predict(X).tolist()
    return jsonify({"predictions": preds})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080)
