import yfinance as yf
import pandas as pd
import numpy as np

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

tickers = ["SHOP", "AAPL", "MSFT", "NVDA", "RTX", "SPY"]


# ======================
# 1. Load Data
# ======================
def load_multi_stock_data(tickers, start="2016-01-01", end="2025-01-01"):
    all_data = []

    for ticker in tickers:
        df = yf.download(ticker, start=start, end=end)

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel(1)

        df["Ticker"] = ticker
        all_data.append(df)

    combined = pd.concat(all_data)
    return combined

# ======================
# 2. Feature Engineering
# ======================
def create_features(df):
    df = df.copy()

    df["Return"] = df["Close"].pct_change()
    df["Volatility"] = df["Return"].rolling(5).std()
    df["Momentum"] = df["Close"] - df["Close"].shift(5)
    df["Trend"] = df["Close"] / df["Close"].rolling(10).mean()

    return df

# ======================
# 3. Clustering
# ======================
def run_clustering(df, n_clusters=4):
    FEATURES = ["Return", "Volatility", "Momentum", "Trend"]

    feature_df = df[FEATURES].dropna()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(feature_df)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)

    df.loc[feature_df.index, "Cluster"] = clusters

    return df, kmeans

# ======================
# 4. Label Regimes
# ======================
def label_clusters(df):
    cluster_names = {
        0: "Stable",
        1: "Explosive Bull",
        2: "Moderate Bull",
        3: "Sell-off"
    }

    df["Regime"] = df["Cluster"].map(cluster_names)
    return df

# ======================
# 5. Analysis Output
# ======================
def analyze_clusters(df, kmeans):
    print("\nCluster Centers (scaled):\n", kmeans.cluster_centers_)

    print("\nCluster Distribution by Ticker:")
    print(pd.crosstab(df["Ticker"], df["Cluster"], normalize="index"))

    print("\nMean Features by Ticker + Cluster:")
    print(df.groupby(["Ticker", "Cluster"])[["Return", "Volatility"]].mean())

    print("\nCluster counts:")
    print(df["Cluster"].value_counts())

# ======================
# 6. Regime Duration
# ======================
def calculate_regime_duration(df):
    df = df.copy()

    df["Regime_Change"] = df.groupby("Ticker")["Cluster"].transform(
    lambda x: (x != x.shift(1)).astype(int)
    )

    df["Regime_Group"] = df.groupby("Ticker")["Regime_Change"].cumsum()

    df = df.dropna(subset=["Cluster"])

    durations = df.groupby(["Ticker", "Regime_Group"]).agg({
        "Cluster": "first",
        "Regime": "first",
        "Close": "count"
    }).rename(columns={"Close": "Duration"})

    print("\n=== Regime Durations ===")
    print(durations.head(10))

    print("\nAverage Duration by Regime:")
    print(durations.groupby("Regime")["Duration"].mean())

    return durations

# ======================
# 7. Regime Transitions
# ======================
def calculate_transitions(df):
    df = df.copy()

    df["Next_Cluster"] = df.groupby("Ticker")["Cluster"].shift(-1)

    transitions = pd.crosstab(
        df["Cluster"], 
        df["Next_Cluster"], 
        normalize="index"
    )

    print("\n=== Transition Matrix ===")
    print(transitions)

    return transitions

# ======================
# 8. Main Pipeline
# ======================
def main():
    df = load_multi_stock_data(tickers)
    df = df.groupby("Ticker").apply(create_features)
    df = df.reset_index(drop=False)

    if "Ticker" not in df.columns:
        df["Ticker"] = df.index.get_level_values(0)

    df, kmeans = run_clustering(df)
    df = label_clusters(df)

    analyze_clusters(df, kmeans)

    durations = calculate_regime_duration(df)
    transitions = calculate_transitions(df)

    cluster_names = {
        0: "Moderate Bull",
        1: "Explosive Bull",
        2: "Stable",
        3: "Sell-off"
    }


if __name__ == "__main__":
    main()
    