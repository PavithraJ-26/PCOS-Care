# PCOS Care: XAI Model with Diet Recommendation

An explainable AI system for detecting Polycystic Ovary Syndrome (PCOS) from ovarian ultrasound images, using a hybrid CNN–XGBoost architecture with LIME-based interpretability and a personalized diet recommendation module.

## Overview

- **Feature extraction:** Custom CNN (3 conv layers — 32/64/128 filters) trained from scratch, producing a 128-dimensional feature vector per image.
- **Classification:** XGBoost (200 estimators, max_depth=5, learning_rate=0.05) performing two binary tasks — abnormality detection and polycystic feature detection.
- **Explainability:** LIME (Local Interpretable Model-Agnostic Explanations) highlights the image regions driving each prediction.
- **Diet recommendation:** Generates a personalized nutrition plan based on the classification outcome.
- **Deployment:** Flask web app for real-time image upload and results.

## Results

| Task | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| Abnormality Detection | 93.87% | 0.96 | 0.95 | 0.96 |
| Polycystic Feature Detection | 89.45% | 0.84 | 0.86 | 0.85 |

Trained and evaluated on 1,468 ovarian ultrasound images (80:20 train-test split).

## Tech Stack

Python, TensorFlow/Keras, XGBoost, LIME, OpenCV, Flask, HTML/CSS/JavaScript

## Project Structure

```
pcos-care/
├── app.py                 # Model training pipeline (CNN + XGBoost)
├── main.py                # Flask app (inference + LIME + diet recommendation)
├── templates/
│   ├── index.html         # Upload page
│   └── result.html        # Results page
├── dataset/
│   └── labels.csv         # Image labels (images not included — see Dataset section)
├── requirements.txt
└── README.md
```

## Dataset

The full image dataset (1,468 ultrasound images) is not included in this repository due to size. It is publicly available on Zenodo: https://zenodo.org/records/14591782

## Setup

```bash
git clone https://github.com/PavithraJ-26/PCOS-Care.git
cd PCOS-Care
pip install -r requirements.txt
```

Place your dataset images under `dataset/images/` matching the paths in `labels.csv`, then run:

```bash
python app.py       # train the model
python main.py       # launch the Flask app at http://localhost:5000
```
