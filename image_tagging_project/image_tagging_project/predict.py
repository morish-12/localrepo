import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

IMG_SIZE = 96
MODEL_PATH = Path("model/image_tagger.keras")
LABELS_PATH = Path("model/labels.json")

def load_artifacts():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run `python train.py` first."
        )
    if not LABELS_PATH.exists():
        raise FileNotFoundError(
            "Label file not found. Run `python train.py` first."
        )

    model = tf.keras.models.load_model(str(MODEL_PATH))
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)
    return model, labels

def prepare_image(image_path: str):
    img = tf.keras.utils.load_img(image_path, target_size=(IMG_SIZE, IMG_SIZE))
    arr = tf.keras.utils.img_to_array(img)
    arr = tf.expand_dims(arr, axis=0)
    arr = preprocess_input(arr)
    return arr

def predict(image_path: str, top_k: int = 3):
    model, labels = load_artifacts()
    image = prepare_image(image_path)
    preds = model.predict(image, verbose=0)[0]
    top_indices = preds.argsort()[::-1][:top_k]
    results = [(labels[i], float(preds[i])) for i in top_indices]
    return results

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>")
        sys.exit(1)

    image_path = sys.argv[1]
    results = predict(image_path)

    print(f"Predictions for: {image_path}")
    for label, score in results:
        print(f"{label:>12s} : {score:.4f}")
