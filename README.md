# FreshScan AI 🍃

A Streamlit web app that tells you whether a fruit or vegetable is **fresh or rotten** from a photo, explains the decision with a **Grad-CAM** heatmap, and gives strawberries a **freshness score out of 10**. The interface is in Arabic.

Built as a team project for the Computer Vision course. A separate Deep Learning course project that experiments with the classifier lives in [fruit-freshness-dl-experiments](https://github.com/IMawaddah/fruit-freshness-dl-experiments).

## Features

- Upload an image or take a photo with your camera
- Classifies 10 fruits and vegetables as fresh or rotten (20 classes): apple, banana, bell pepper, carrot, cucumber, mango, orange, potato, strawberry and tomato
- Shows the prediction confidence
- Explainable AI: a Grad-CAM heatmap highlights the image regions that drove the prediction
- Freshness score (0 to 10) for strawberries, from a separate regression model

## How it works

| Component | Model | File |
|---|---|---|
| Fresh / rotten classifier | EfficientNet (Keras / TensorFlow) | `best_fruit_model.keras` |
| Strawberry freshness score | EfficientNet-B0 regressor (PyTorch) | `best_model-2.pth` |

Images are resized to 224 x 224 before prediction.

### 1. Fresh / rotten classifier

- Dataset: [Fruits and Vegetables Dataset](https://www.kaggle.com/datasets/muhriddinmuxiddinov/fruits-and-vegetables-dataset) (12,000 images, 20 classes), split 70 / 15 / 15.
- Model: EfficientNetB0 pretrained on ImageNet with a new classification head.
- Hyperparameters chosen with Optuna (10 trials). Best: Adam, learning rate 0.00089, weight decay 0.00022, dropout 0.29, 64 dense units, batch size 32.
- Grad-CAM explains each prediction.

### 2. Strawberry freshness score

The Kaggle dataset only says fresh or rotten, so we built our own labels: the team **rated 572 rotten-strawberry images by hand on a 1 to 10 scale** ([`data/strawberry_freshness_scores.csv`](data/strawberry_freshness_scores.csv)).

- Model: EfficientNet-B0 (PyTorch, frozen backbone) with a regression head that predicts the score.
- Weighted Huber loss and a score-balanced sampler, because most images are low scores (322 rotten, 166 medium, 84 fresh).
- Split 400 / 86 / 86 (train / validation / test), stratified by score band.

## Results

All numbers are taken from the saved outputs in the notebooks.

| Model | Test set | Result |
|---|---|---|
| Fresh / rotten classifier | 1,781 images | **96% accuracy** (macro F1 0.96) |
| Strawberry freshness score | 86 images | **MAE 0.92**, RMSE 1.43 (on the 1 to 10 scale) |

The classifier's weakest class is rotten bell pepper (F1 0.89). Fresh and rotten strawberry both reach F1 1.00.

## Training notebooks

| Notebook | What it does |
|---|---|
| [`notebooks/freshness_classification.ipynb`](notebooks/freshness_classification.ipynb) | Data split, Optuna tuning, training, evaluation, Grad-CAM |
| [`notebooks/strawberry_freshness_score.ipynb`](notebooks/strawberry_freshness_score.ipynb) | Regression model trained on our hand-made scores |

Both were written for Google Colab and read and save files under `/content/drive/MyDrive/`, so update those paths to run them elsewhere. The score notebook saves `best_model.pth`; the app loads it as `best_model-2.pth`.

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
├── app.py                    # Streamlit application
├── best_fruit_model.keras    # Fresh / rotten classifier
├── best_model-2.pth          # Strawberry freshness score model
├── notebooks/                # Training and evaluation notebooks
├── data/
│   └── strawberry_freshness_scores.csv   # Our manual 1–10 ratings
├── docs/
│   └── presentation.pdf      # Project presentation
├── requirements.txt
└── runtime.txt               # Python version for deployment
```

## Team

Toleen Alhuthali, Razan Alturkistani, Mawadda Alshebly, Dana Bafaqih and Alaa Ajlan.

## Tech stack

Python, Streamlit, TensorFlow / Keras, PyTorch, torchvision, Optuna, scikit-learn, Pillow, NumPy, Matplotlib.
