"""
Full Workflow: Stock Return Prediction for Shopify (SHOP)

This file captures the full modeling process:
- baseline model
- feature engineering
- model comparison
- market context
- regression analysis

Key Finding:
~54% accuracy, matching baseline → no real predictive signal
"""

import yfinance as yf
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, mean_absolute_error, mean_squared_error, r2_score


# ======================
# 1. Load Data
# ======================
df = yf.download("SHOP", start="2020-01-01", end="2025-01-01")
df.columns = df.columns.droplevel(1)

print("\nData Loaded\n", df.head())


# ======================
# 2. Baseline Features
# ======================
df['Return'] = df['Close'].pct_change()
df['MA_5'] = df['Close'].rolling(5).mean()
df['MA_10'] = df['Close'].rolling(10).mean()
df['Volatility'] = df['Return'].rolling(5).std()


# ======================
# 3. Baseline Target (1-day)
# ======================
df['Target'] = (df['Return'].shift(-1) > 0).astype(int)
df = df.dropna()

X = df[['Return', 'MA_5', 'MA_10', 'Volatility']]
y = df['Target']

X_train, X_test, y_train, y_test = train_test_split(X, y, shuffle=False)


# ======================
# 4. Random Forest (Baseline)
# ======================
model = RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42)
model.fit(X_train, y_train)

print("\nBaseline Accuracy:", model.score(X_test, y_test))


# ======================
# 5. Logistic Regression
# ======================
model2 = LogisticRegression(max_iter=1000)
model2.fit(X_train, y_train)

print("\nLogistic Accuracy:", model2.score(X_test, y_test))


# ======================
# 6. Cross Validation
# ======================
scores = cross_val_score(model, X, y, cv=5)
print("\nCV Scores:", scores)
print("CV Average:", scores.mean())


# ======================
# 7. Feature Engineering Upgrade
# ======================
df['Momentum'] = df['Close'] - df['Close'].shift(5)

delta = df['Close'].diff()
gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)

rs = gain.rolling(14).mean() / loss.rolling(14).mean()
df['RSI'] = 100 - (100 / (1 + rs))

df['Return_1'] = df['Return'].shift(1)
df['Return_2'] = df['Return'].shift(2)

df = df.dropna()

X = df[
    ['Return', 'MA_5', 'MA_10', 'Volatility',
     'Momentum', 'RSI', 'Return_1', 'Return_2']
]
y = df['Target']

X_train, X_test, y_train, y_test = train_test_split(X, y, shuffle=False)

model3 = RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42)
model3.fit(X_train, y_train)

print("\nFeature Engineered Accuracy:", model3.score(X_test, y_test))


# ======================
# 8. Market Context (SPY)
# ======================
spy = yf.download("SPY", start="2020-01-01", end="2025-01-01")
spy.columns = spy.columns.droplevel(1)

df['SPY_Return'] = spy['Close'].pct_change()
df['SPY_MA_5'] = spy['Close'].rolling(5).mean()
df['SPY_Momentum'] = spy['Close'] - spy['Close'].shift(5)

df = df.dropna()

# NEW TARGET (5-day)
df['Target'] = (df['Close'].shift(-5) > df['Close']).astype(int)
df = df.dropna()

X = df[
    ['Return', 'MA_5', 'MA_10', 'Volatility',
     'Momentum', 'RSI', 'Return_1', 'Return_2',
     'SPY_Return', 'SPY_MA_5', 'SPY_Momentum']
]
y = df['Target']

X_train, X_test, y_train, y_test = train_test_split(X, y, shuffle=False)

model4 = RandomForestClassifier(
    n_estimators=200,
    max_depth=5,
    random_state=42,
    class_weight='balanced'
)
model4.fit(X_train, y_train)

print("\nMarket Context Accuracy:", model4.score(X_test, y_test))
print("\nTarget Distribution:\n", df['Target'].value_counts(normalize=True))


# ======================
# 9. Bias Analysis
# ======================
preds = model4.predict(X_test)

print("\nPrediction Bias:")
print("Predicted % of 1s:", np.mean(preds))
print("Actual % of 1s:", np.mean(y_test))

print("\nClassification Report:\n", classification_report(y_test, preds))


# ======================
# 10. Regression Model
# ======================

# New regression target
df['Target'] = df['Return'].shift(-5)

# Clean again
df = df.dropna()

# Reconstruct X and y
X = df[
    ['Return', 'MA_5', 'MA_10', 'Volatility',
     'Momentum', 'RSI', 'Return_1', 'Return_2',
     'SPY_Return', 'SPY_MA_5', 'SPY_Momentum']
]

y = df['Target']

# Split AFTER rebuilding
X_train, X_test, y_train, y_test = train_test_split(X, y, shuffle=False)

# Train
model5 = LinearRegression()
model5.fit(X_train, y_train)

# Predict
preds = model5.predict(X_test)

# Metrics
mae = mean_absolute_error(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))
r2 = r2_score(y_test, preds)

print("\nRegression Results:")
print("MAE:", mae)
print("RMSE:", rmse)
print("R²:", r2)
