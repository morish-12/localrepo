# Image Tagging Project (Python)

A simple, practical image classification project using **TensorFlow / Keras** and a **MobileNetV2** transfer-learning model.

It can classify common image classes from the CIFAR-10 dataset:
- airplane
- automobile
- bird
- cat
- deer
- dog
- frog
- horse
- ship
- truck

## Folder structure

```text
image_tagging_project/
├── app.py
├── predict.py
├── train.py
├── requirements.txt
├── model/
├── uploads/
├── data/
├── static/
│   └── style.css
└── templates/
    └── index.html
```

## 1) Install dependencies

```bash
pip install -r requirements.txt
```

## 2) Train the model

```bash
python train.py
```

This will:
- download CIFAR-10 automatically
- train the classifier
- save the trained model in `model/image_tagger.keras`
- save label mapping in `model/labels.json`

## 3) Run the Flask web app

```bash
python app.py
```

Open:
```bash
http://127.0.0.1:5000
```

## 4) Predict from command line

```bash
python predict.py path/to/image.jpg
```

## Notes
- The model is intentionally simple and beginner-friendly.
- For a custom dataset like `cat`, `dog`, `car` only, you can replace CIFAR-10 with your own folder-based dataset later.
- If you want a higher-accuracy version, fine-tune more layers or use a larger dataset.
