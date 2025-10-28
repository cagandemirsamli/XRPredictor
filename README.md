# XRP Price Prediction & AI Crypto Trader

This project documents a 3-month journey of building a machine-learning pipeline to predict XRP/USDT price movements using 1-hour candle data.

The initial goal was to develop a model that could one day power a real-time AI trading agent — but along the way, it evolved into a deeper exploration of financial data unpredictability, model limitations, and what truly separates signal from noise in crypto markets.

## Objectives
- Gather and preprocess historical market data from Binance.

- Engineer predictive features capturing volatility, momentum, and liquidity behavior.

- Train a variety of ML and DL architectures to forecast the next-hour return direction.

- Evaluate the results using both regression and classification metrics.

- Understand the limits of short-term predictability in highly efficient markets like XRP.

## Overview

Two main environments were used:

- PyCharm for data preparation, feature engineering, and classical model experiments.

- Google Colab for deep-learning architectures (due to GPU access).

## Baseline Modeling Results

Below are representative results from key experiments.
All metrics are averaged directional accuracy (DA), mean absolute error (MAE), mean squared error (MSE), root mean squared error (RMSE), and R².

| Model | Train DA | Val DA | Test DA | Notes |
|--------|-----------|--------|---------|-------|
| **Naive Forecast** | – | – | **46.24 %** | Random-walk baseline |
| **Moving Average** | – | – | **47.36 %** | Slight smoothing, no predictive power |
| **Linear Regression** | 51.25 % | 49.82 % | **50.66 %** | Barely above chance |
| **ElasticNet** | 49.76 % | 51.10 % | **50.36 %** | Regularization offers no edge |
| **Random Forest Regressor** | **94.51 %** | 50.76 % | **48.92 %** | Heavy overfitting despite strong train fit |
| **XGBoost Regressor** | 77.40 % | **52.07 %** | **50.14 %** | Stable yet directionally flat |
| **LightGBM Regressor** | 49.76 % | 51.10 % | **50.36 %** | No discernible advantage |

Bottom line:
Regardless of model complexity, all architectures converged near 50 % directional accuracy — indicating no statistically significant predictive edge.


## Deep Learning Modeling Results

A full suite of neural architectures was implemented and trained on XRP-USDT 1-hour candle data.
Each model was carefully tuned with callbacks (early stopping, learning-rate schedulers, and checkpointing).

Experiments included both regression (predicting next-hour return or price) and classification (predicting up/down movement) settings.

### Dense Networks:

| Model | Setup | Directional Accuracy | Notes |
|--------|--------|----------------------|-------|
| **Simple Dense (24-hour window)** | 2 hidden layers | 50 % | Baseline dense architecture — no edge |
| **Simple Dense (168-hour window)** | Same structure, longer context | 50 % | Longer lookback does not help; still random-like |
| **Advanced Dense** | Multiple 512-256-128-64 layers + dropout + batch norm | 50 – 51 % | More depth and regularization stabilized training but no accuracy gain |

### Convolutional Networks:

| Model | Description | Directional Accuracy | Notes |
|--------|--------------|----------------------|-------|
| **Simple CNN** | 1 × Conv1D → GlobalAveragePooling | 50 % | Captures local temporal patterns but lacks predictive power |
| **Advanced CNN** | Multi-dilated Conv1D stacks (64–128 filters) + dropout + batch norm | 50 % | Smoother convergence, no generalization advantage |


### LSTM Networks

| Model | Description | Directional Accuracy | Notes |
|--------|--------------|----------------------|-------|
| **Stacked LSTM (Regression)** | 3-layer (256→128→64) + dense head | 50 % | Complex temporal modeling failed to generalize |
| **Simple LSTM (Classification)** | Binary (up/down) sigmoid output | **51.7 %** | Slight edge over random guessing — highest DA achieved |
| **Stacked LSTM (Classification)** | Same architecture with binary target | 51 % | Confirms model capacity was not the limiting factor |

### Transformer

| Model | Description | Directional Accuracy | Notes |
|--------|--------------|----------------------|-------|
| **Transformer Encoder** | Multi-head self-attention with positional encoding; single encoder stack followed by dense output head | 51 % | Demonstrated stable training but minimal directional improvement; performance similar to LSTM |


### Ensemble Model

| Model | Description | Directional Accuracy | Notes |
|--------|--------------|----------------------|-------|
| **Stacked Ensemble** | Combined predictions from LSTM, CNN, Dense, and Transformer models using a meta dense head | **51.3 %** | Best overall experiment; small but consistent improvement over single-model baselines |

---

### Multi-Class & Extended Experiments

| Experiment | Description | Accuracy / Takeaway |
|-------------|--------------|---------------------|
| **3-Class LSTM (Up/Down/Flat)** | Threshold = 0.001–0.002–0.0015 | ≈ 50 %  → Adding a “flat” class did not improve separability |
| **Feature Importance Reduction** | LightGBM → dropped 8 least-important features | ≈ 50 %  → Removing noise did not reveal signal |
| **Alternative Scalers** | Robust / Quantile / Power Transformers | 50–52 %  → PowerTransformer performed best, marginally improving stability |
| **4-Hour Target Window** | Predicting 4-hour direction | ≈ 52 %  → Slightly higher DA, implying reduced noise on longer horizons |
| **Feature Expansion** | Added multi-timeframe momentum, volatility regimes, session-based features | 50–52 %  → Broader context improved stability, not accuracy |

## Summary:
Across all deep-learning trials — from shallow dense nets to stacked recurrent and convolutional models — performance consistently hovered around 50–52 % directional accuracy.
These results underline how market efficiency and micro-level volatility overwhelm pattern recognition in high-frequency crypto prediction.

While no model achieved exploitable accuracy, the process produced:

- a fully modular experimental framework (windowing, scaling, callbacks, evaluation),

- deep insights into data leakage, scaling artifacts, and non-stationarity, and

- a realistic understanding of ML limits in financial forecasting.


## Key Challenges & Lessons Learned

1. Data Non-Stationarity

Crypto markets evolve rapidly; relationships that held in 2019 vanish by 2024.
This forced constant retraining and exposed the fragility of static models.

2. Hidden Leakage

Some early pipelines leaked future information via rolling windows.
Once corrected, “miraculous” 60 % accuracies dropped to near random — a harsh but crucial lesson.

3. Overfitting Everywhere

Tree ensembles and deep nets produced dazzling training metrics (90 %+) yet collapsed in testing.
It taught me that high train accuracy is often the biggest red flag in financial modeling.

4. Preprocessing Pitfalls

Scaling inconsistencies led to confusingly identical evaluation metrics across runs.
After deep debugging, I found certain preprocessing steps were being silently cached, causing unseen data overlap.

5. Metrics Misleading the Story

Regression metrics like MAE or RMSE occasionally improved without any change in direction accuracy.
That highlighted how classification of sign (up/down) is the only meaningful evaluation for trading models.

6. The Plateau

After dozens of architectures — from simple Dense networks to stacked LSTMs and CNN hybrids — performance plateaued around 50 – 52 %.
The realization: sometimes, the data simply doesn’t want to be predicted.


## Reflections

What started as a trading project ended up being a study in market efficiency, noise dominance, and experimental discipline.
It taught me how deceptive metrics can be, how fragile pipelines become in time-dependent data, and how humility is often the final stage of machine-learning experimentation.

Even though the model didn’t achieve financial success, it succeeded as a complete ML research pipeline — covering data engineering, feature design, cross-validation, leakage control, and interpretability.


## Tech Stack

Languages: Python 3.11

Libraries: pandas, numpy, scikit-learn, xgboost, lightgbm, tensorflow, keras, matplotlib

Environments: PyCharm (local) | Google Colab (GPU)

## Disclaimer

This repository is for research and educational purposes only.
It is not financial advice and does not claim any profitable predictive performance.
All models perform near random chance when evaluated honestly on unseen data.


## Author

Çağan Demir Samlı
Computer Engineering @ Koç University
AI & ML Research Enthusiast | Entrepreneur