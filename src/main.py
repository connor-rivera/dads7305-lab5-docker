"""Serve the Iris model over HTTP.

Routes:
  GET  /         web form (templates/predict.html)
  GET  /health   200 once the model is loaded
  POST /predict  form or JSON with the four measurements
"""
import os

import numpy as np
from flask import Flask, jsonify, render_template, request
from ai_edge_litert.interpreter import Interpreter

MODEL_PATH = os.environ.get("MODEL_PATH", "model/iris.tflite")
FEATURES = ["sepal_length", "sepal_width",
            "petal_length", "petal_width"]
CLASSES = ["Setosa", "Versicolor", "Virginica"]

app = Flask(__name__, static_folder="statics")
# Loaded once per worker when the server starts. Each gunicorn
# sync worker handles one request at a time, so one shared
# interpreter per worker is safe.
interpreter = Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()
IN = interpreter.get_input_details()[0]["index"]
OUT = interpreter.get_output_details()[0]["index"]


def read_features(data):
    """Return a 1x4 array, or raise ValueError."""
    values = []
    for name in FEATURES:
        if name not in data:
            raise ValueError(f"missing field: {name}")
        try:
            v = float(data[name])
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a number")
        if not 0 < v < 30:
            raise ValueError(f"{name} must be between 0 and 30 cm")
        values.append(v)
    return np.array([values], dtype="float32")


@app.get("/")
def home():
    return render_template("predict.html")


@app.get("/health")
def health():
    return jsonify(status="ok", model=MODEL_PATH)


@app.post("/predict")
def predict():
    data = request.get_json(silent=True) or request.form
    try:
        x = read_features(data)
    except ValueError as e:
        return jsonify(error=str(e)), 400
    interpreter.set_tensor(IN, x)
    interpreter.invoke()
    probs = interpreter.get_tensor(OUT)[0]
    i = int(np.argmax(probs))
    return jsonify(predicted_class=CLASSES[i],
                   confidence=round(float(probs[i]), 3))


if __name__ == "__main__":
    # Local dev only; the container runs gunicorn instead
    port = int(os.environ.get("PORT", "8080"))
    app.run(host="0.0.0.0", port=port)
