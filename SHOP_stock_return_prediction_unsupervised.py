"""
Market Regime Detection using KMeans Clustering

Identifies market behavior regimes based on:
- Returns
- Volatility
- Momentum
- Trend
"""

import yfinance as yf
import pandas as pd
import numpy as np

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


# ======================
# 1. Load Data
# ======================
def load_data(ticker="SHOP", start="2016-01-01", end="2025-01-01"):
    df = yf.download(ticker, start=start, end=end)

    # Flatten multi-index columns if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)

    print("\nData Loaded:\n", df.head())
    return df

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
        0: "Stable Bearish",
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

    print("\nCluster Means:")
    print(df.groupby("Cluster")[["Return", "Volatility", "Momentum"]].mean())

    print("\nCluster Distribution:")
    print(df["Cluster"].value_counts())

    print("\nSample (2020–2022):")
    print(df[["Close", "Cluster"]].loc["2020":"2022"].head(20))

# ======================
# 6. Visualization (optional)
# ======================
def plot_clusters(df):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(12, 6))
    plt.scatter(df.index, df["Close"], c=df["Cluster"], cmap="viridis")
    plt.title("Market Regimes (Clusters)")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.show()

# ======================
# 7. Regime Duration
# ======================
def calculate_regime_duration(df):
    df = df.copy()

    df["Regime_Change"] = (df["Cluster"] != df["Cluster"].shift(1)).astype(int)
    df["Regime_Group"] = df["Regime_Change"].cumsum()

    df = df.dropna(subset=["Cluster"])

    durations = df.groupby("Regime_Group").agg({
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
# 8. Regime Transitions
# ======================
def calculate_transitions(df):
    df = df.copy()

    df["Next_Cluster"] = df["Cluster"].shift(-1)

    transitions = pd.crosstab(df["Cluster"], df["Next_Cluster"], normalize="index")

    print("\n=== Transition Matrix ===")
    print(transitions)

    return transitions

# ======================
# 9. Transistion Heatmap
# ======================
def plot_transition_heatmap(transitions, cluster_names):
    import matplotlib.pyplot as plt
    import seaborn as sns

    # Rename rows and columns using cluster names
    transitions_named = transitions.copy()
    transitions_named.index = transitions_named.index.map(cluster_names)
    transitions_named.columns = transitions_named.columns.map(cluster_names)

    plt.figure(figsize=(10, 7))

    sns.heatmap(
        transitions_named,
        annot=True,
        fmt=".2f",
        cmap="RdYlGn",
        center=0.25,  
        linewidths=0.5,
        cbar_kws={"label": "Transition Probability"}
    )

    plt.title("Market Regime Transition Probabilities", fontsize=14)
    plt.xlabel("Next Regime")
    plt.ylabel("Current Regime")

    plt.xticks(rotation=45)
    plt.yticks(rotation=0)

    plt.tight_layout()
    plt.show()

# ======================
# 10. Main Pipeline
# ======================
def main():
    df = load_data()
    df = create_features(df)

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

    plot_transition_heatmap(transitions, cluster_names)



    # Optional plot
    # plot_clusters(df)

if __name__ == "__main__":
    main()
