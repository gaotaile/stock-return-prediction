# Stock Return Prediction with Machine Learning

## Overview

This project explores whether common technical indicators can be used to predict short-term stock returns. Using historical data from Shopify (SHOP), multiple machine learning models were developed and evaluated to assess predictive performance.

The project focuses not only on model building, but on **diagnosing model behavior, evaluating limitations, and interpreting results realistically**.

---

## Objective

To determine whether price-based features and technical indicators provide meaningful predictive signal for stock price movements and returns.

---

## Data

* Source: Yahoo Finance (via `yfinance`)
* Asset: Shopify (SHOP)
* Timeframe: 2020–2025
* Market Context: S&P 500 ETF (SPY)

---

## Feature Engineering

The following features were constructed:

* **Returns** (daily percentage change)
* **Moving Averages** (5-day, 10-day)
* **Volatility** (rolling standard deviation)
* **Momentum** (price change over 5 days)
* **RSI (Relative Strength Index)**
* **Lagged Returns** (Return₁, Return₂)
* **Market Features**:

  * SPY Returns
  * SPY Moving Average
  * SPY Momentum

---

## Models Used

### Classification Models

* Random Forest Classifier
* Logistic Regression

Target:

* Predict whether price increases over a future horizon (1-day and 5-day)

### Regression Model

* Linear Regression

Target:

* Predict future return magnitude (5-day forward return)

---

## Results

### Classification

* Accuracy stabilized around **~54%**, matching baseline performance
* Models showed **strong prediction bias** (overpredicting one class)
* Poor recall for minority class (downward movement)

### Regression

* MAE: ~0.024
* RMSE: ~0.036
* **R²: -0.14**

→ Model performed **worse than predicting the mean**

---

## Key Findings

* Technical indicators alone **do not provide meaningful predictive power** for short-term stock returns
* Models tend to exploit **class imbalance and directional bias**, rather than learn true patterns
* Adding market context (SPY) **did not significantly improve performance**
* Even with feature engineering and longer prediction horizons, **signal remained weak**

---

## Interpretation

This project demonstrates that:

> Short-term stock movements are largely driven by noise when only price-based features are used.

The results highlight the importance of:

* external data (macro, sentiment, fundamentals)
* careful evaluation beyond accuracy
* distinguishing statistical significance from real-world usefulness

---

## Project Structure

```
stock-return-prediction/
│
├── src/
│   ├── model.py                    (your original project)
│   ├── regime_model.py             (single stock)
│   └── multi_stock_regime.py       (multi-stock)
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

## How to Run

1. Clone the repository:

```
git clone https://github.com/YOUR_USERNAME/stock-return-prediction.git
cd stock-return-prediction
```

2. Install dependencies:

```
pip install -r requirements.txt
```

3. Run the model:

```
python src/model.py
```

---

## Future Improvements

* Incorporate macroeconomic indicators (interest rates, inflation)
* Add sentiment data (news, earnings reports)
* Expand to multi-stock datasets
* Explore time-series models (ARIMA, LSTM)
* Predict volatility or large price movements instead of direction

---

## Key Takeaway

This project emphasizes **critical evaluation over blind modeling**.

Rather than optimizing for accuracy alone, it demonstrates how:

* models can appear to perform well while learning nothing meaningful
* proper diagnostics reveal underlying weaknesses
* real-world data science requires interpreting results, not just producing them

---
Multi-Stock Market Regime Analysis

This extension applies unsupervised learning to identify and compare market regimes across multiple assets.

Assets analyzed:

SHOP, AAPL, MSFT, NVDA, RTX, SPY

Key features:

Return
Volatility
Momentum
Trend

Methods:

KMeans clustering for regime detection
Regime duration analysis
Transition probability modeling

Key Findings:

Growth stocks (e.g., NVDA, SHOP) exhibit significantly more extreme regimes
Stable assets (SPY, RTX) remain in low-volatility states most of the time
Regimes are short-lived, but exhibit strong persistence
Sell-offs often transition rapidly into recovery phases
---

## Author

Tyler Gordon
University of Notre Dame – Business Analytics

---
