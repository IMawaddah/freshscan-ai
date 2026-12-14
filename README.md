# FreshScan AI 🍃

A Streamlit web app that tells you whether a fruit or vegetable is **fresh or rotten** from a photo, explains the decision with a **Grad-CAM** heatmap, and gives strawberries a **freshness score out of 10**. The interface is in Arabic.

## One interface, two projects

Our team built this interface once and used it for two different course projects. The models are trained in their own repositories; this one only holds the app.

| Project | What it adds | Repository |
|---|---|---|
| Computer Vision | Fresh / rotten classifier tuned with Optuna, our own hand-rated strawberry scores (572 images, 1 to 10), and the freshness score model | [fruit-freshness-cv](https://github.com/IMawaddah/fruit-freshness-cv) |
| Deep Learning | A baseline EfficientNetB0 classifier, twelve controlled training experiments and a research paper | [fruit-freshness-dl-experiments](https://github.com/IMawaddah/fruit-freshness-dl-experiments) |

The two model files in `models/` come from the Computer Vision project's course submission. That repository also has a post-course refined version of the classifier (seeded, class-balanced).

## Features

- Upload an image or take a photo with your camera
- Classifies 10 fruits and vegetables as fresh or rotten (20 classes): apple, banana, bell pepper, carrot, cucumber, mango, orange, potato, strawberry and tomato
- Shows the prediction confidence
- Explainable AI: a Grad-CAM heatmap highlights the image regions that drove the prediction
- Freshness score (0 to 10) for strawberries, from a separate regression model

## How it works

| Component | Model | File | Trained in |
|---|---|---|---|
| Fresh / rotten classifier | EfficientNetB0 (Keras / TensorFlow), 96% test accuracy | `models/best_fruit_model.keras` | [fruit-freshness-cv](https://github.com/IMawaddah/fruit-freshness-cv) |
| Strawberry freshness score | EfficientNet-B0 regressor (PyTorch), test MAE 0.92 | `models/best_model-2.pth` | [fruit-freshness-cv](https://github.com/IMawaddah/fruit-freshness-cv) |

Images are resized to 224 x 224 before prediction. When the classifier says the image is a strawberry, the app also runs the score model.

## Getting started

Requirements: Python 3.11.

```bash
git clone https://github.com/IMawaddah/freshscan-ai.git
cd freshscan-ai
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL that Streamlit prints (usually `http://localhost:8501`).

## Project structure

```
.
├── app.py                      # Streamlit interface (layout and Arabic text)
├── freshscan/
│   ├── config.py               # class names, Arabic names, emojis, model paths
│   ├── classifier.py           # fresh / rotten prediction, Grad-CAM, heatmap overlay
│   ├── freshness_score.py      # strawberry freshness score model (PyTorch)
│   └── styles.py               # app theme (CSS)
├── models/
│   ├── best_fruit_model.keras  # fresh / rotten classifier
│   └── best_model-2.pth        # strawberry freshness score model
├── tests/                      # pytest: config, both models on CPU, app start-up
├── requirements.txt
└── runtime.txt                 # Python version for deployment
```

## Tests

```bash
pip install pytest
pytest      # about 15 seconds on a laptop CPU
```

The tests load both model files, run a prediction, a Grad-CAM map and a freshness score on a synthetic image, and start the app headless. GitHub Actions runs them with the linter on every push.

## Team

The team members of each project are listed in its repository.

## Tech stack

Python, Streamlit, TensorFlow / Keras, PyTorch, torchvision, Pillow, NumPy, Matplotlib.
