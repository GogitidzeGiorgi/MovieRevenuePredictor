# 🎬 Pre-Release Movie Revenue Prediction

This project implements a machine learning pipeline for predicting movie box-office revenue **before release**, using only information available during production and marketing. The goal is to model financial performance under realistic industry constraints while avoiding post-release data leakage.

---

## 📌 Overview

The system processes raw TMDB metadata, performs structured feature engineering, and trains a linear regression model using gradient descent. Special care is taken to ensure data integrity, reproducibility, and realistic evaluation.

Key objectives:
- Prevent information leakage
- Handle heterogeneous and noisy data
- Build an interpretable, reproducible pipeline
- Evaluate performance using time-aware splits

---

## 📂 Dataset

Source: TMDB Movie Metadata (Kaggle)

Features include:
- Budget and release date
- Cast and crew
- Genres and studios
- Languages and countries

Several columns are stored as string-encoded lists and dictionaries and are normalized during preprocessing.

---

## 📊 Data Splitting

Data is split chronologically to reflect real-world forecasting conditions:

| Split | Period |
|-------|---------|
| Train | ≤ 2011 |
| Val   | 2012–2013 |
| Test  | ≥ 2014 |

This prevents training on future information.

---

## 🧠 Model

- Linear Regression implemented from scratch
- Optimized with gradient descent
- Mean Squared Error loss
- Explicit bias term
- Target variable: log-scaled revenue

The model learns a log-linear relationship between pre-release features and revenue.

---

## 📈 Results

Performance is measured using tolerance-based relative error on log-scaled revenue.

### Accuracy

| Split | ≤5% | ≤10% | ≤15% | ≤20% |
|-------|------|------|------|------|
| Train | 62.6% | 83.4% | 91.0% | 94.7% |
| Val   | 62.4% | 83.1% | 89.5% | 93.4% |
| Test  | 66.2% | 83.8% | 91.2% | 94.4% |

Results indicate consistent generalization.

---

## 📐 Visualizations

- Training loss convergence
- Actual vs. predicted revenue (log scale)

All figures are stored in the `figures/` directory.

---

## ▶️ Usage

Run the full pipeline in order:

```bash
python src/python/copy_data.py
python src/python/scrape_wikipedia.py
python src/python/prep_wiki_data.py
python src/python/preprocess_data.py
python src/python/split_training_data.py
python src/python/linear_regression.py
