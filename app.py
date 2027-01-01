
from flask import Flask, render_template, request, jsonify
import pandas as pd
import joblib
import json
import math

app = Flask(__name__)

# Load the trained ML model
model = joblib.load("model.joblib")

# Load model evaluation results
with open("results.json", "r") as f:
    results = json.load(f)


# Display the dashboard
@app.route("/")
def index():
    return render_template("index.html", results=results)


# Prediction API
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        rssi = float(data["rssi"])

        if not math.isfinite(rssi) or not -100 <= rssi <= -50:
            return jsonify({
                "error": "RSSI must be between -100 and -50 dBm"
            }), 400

        X_new = pd.DataFrame({
            "rssi_dbm": [rssi]
        })

        prediction = model.predict(X_new)[0]

        return jsonify({
            "rssi": rssi,
            "throughput": round(float(prediction), 2)
        })

    except (ValueError, TypeError, KeyError):
        return jsonify({"error": "Invalid RSSI input"}), 400

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8180, debug=False)

