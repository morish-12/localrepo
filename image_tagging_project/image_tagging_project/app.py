import json
import os
from pathlib import Path

import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request, redirect, url_for, flash, send_from_directory
from werkzeug.utils import secure_filename
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

app = Flask(__name__)
app.secret_key = "image-tagging-secret-key"

UPLOAD_FOLDER = Path("uploads")
UPLOAD_FOLDER.mkdir(exist_ok=True)

MODEL_PATH = Path("model/image_tagger.keras")
LABELS_PATH = Path("model/labels.json")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

IMG_SIZE = 96

model = None
labels = None

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def load_artifacts():
    global model, labels
    if model is None or labels is None:
        if not MODEL_PATH.exists() or not LABELS_PATH.exists():
            raise FileNotFoundError(
                "Model files not found. Run `python train.py` first."
            )
        model = tf.keras.models.load_model(str(MODEL_PATH))
        with open(LABELS_PATH, "r", encoding="utf-8") as f:
            labels = json.load(f)
    return model, labels

def predict_image(file_path):
    model, labels = load_artifacts()
    img = tf.keras.utils.load_img(file_path, target_size=(IMG_SIZE, IMG_SIZE))
    arr = tf.keras.utils.img_to_array(img)
    arr = tf.expand_dims(arr, axis=0)
    arr = preprocess_input(arr)
    preds = model.predict(arr, verbose=0)[0]
    idx = int(np.argmax(preds))
    confidence = float(preds[idx])
    return labels[idx], confidence, [(labels[i], float(preds[i])) for i in preds.argsort()[::-1][:3]]

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", prediction=None, top3=None, filename=None)

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        flash("No file part in the request.")
        return redirect(url_for("index"))

    file = request.files["file"]
    if file.filename == "":
        flash("No file selected.")
        return redirect(url_for("index"))

    if not allowed_file(file.filename):
        flash("Unsupported file type. Please upload PNG, JPG, JPEG, or WEBP.")
        return redirect(url_for("index"))

    filename = secure_filename(file.filename)
    save_path = UPLOAD_FOLDER / filename
    file.save(str(save_path))

    try:
        prediction, confidence, top3 = predict_image(save_path)
    except Exception as e:
        flash(str(e))
        return redirect(url_for("index"))

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=f"{confidence * 100:.2f}%",
        top3=top3,
        filename=filename
    )

@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(str(UPLOAD_FOLDER.resolve()), filename)

if __name__ == "__main__":
    app.run(debug=True)
