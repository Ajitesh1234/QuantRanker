"""
Quant Stock Ranker — Streamlit Web Dashboard
"""

import pandas as pd
import plotly.express as px
import streamlit as st
from pathlib import Path

# Page Config
st.set_page_config(
    page_title="AI Quant Stock Ranker",
    page_icon="📈",
    layout="wide",
)

# Paths
BASE_DIR = Path(__file__).resolve().parent
SIGNALS_PATH = BASE_DIR / "data" / "latest_live_signals.csv"

@st.cache_data(ttl=300)
def load_signals():
    if not SIGNALS_PATH.exists():
        return None
    df = pd.read_csv(SIGNALS_PATH)
    return df

# Header
st.title("📈 AI Cross-Sectional Stock Ranker")
st.markdown("Automated daily stock ranking engine powered by LightGBM LambdaRank.")

df = load_signals()

if df is None:
    st.error("⚠️ No live signals found. Please run `python run_backend.py` first.")
else:
    latest_date = df["date"].iloc[0]
    total_stocks = len(df)

    # Top Metrics Row
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Signal Date", latest_date)
    col2.metric("Universe Size", f"{total_stocks} Tickers")
    col3.metric("Top Pick (Long)", df.iloc[0]["ticker"])
    col4.metric("Bottom Pick (Short)", df.iloc[-1]["ticker"])

    st.markdown("---")

    # Main Tabs
    tab1, tab2, tab3 = st.tabs(["🟢 Top Buy Candidates", "🔴 Top Sell / Avoid Candidates", "📊 Full Universe & Analytics"])

    with tab1:
        st.subheader("Top 10 Long Picks (Decile 10)")
        top_longs = df[df["decile"] == 10].head(10)[["rank", "ticker", "predicted_score"]]
        
        col_table, col_chart = st.columns([1, 1])
        with col_table:
            st.dataframe(top_longs, hide_index=True, use_container_width=True)
        with col_chart:
            fig_long = px.bar(
                top_longs,
                x="ticker",
                y="predicted_score",
                title="Top Longs Predicted Score",
                color="predicted_score",
                color_continuous_scale="Greens",
            )
            st.plotly_chart(fig_long, use_container_width=True)

    with tab2:
        st.subheader("Top 10 Short Picks (Decile 1)")
        top_shorts = df[df["decile"] == 1].tail(10)[["rank", "ticker", "predicted_score"]].sort_values("rank", ascending=True)
        
        col_table, col_chart = st.columns([1, 1])
        with col_table:
            st.dataframe(top_shorts, hide_index=True, use_container_width=True)
        with col_chart:
            fig_short = px.bar(
                top_shorts,
                x="ticker",
                y="predicted_score",
                title="Top Shorts Predicted Score",
                color="predicted_score",
                color_continuous_scale="Reds_r",
            )
            st.plotly_chart(fig_short, use_container_width=True)

    with tab3:
        st.subheader("All Ranked Tickers")
        search_ticker = st.text_input("Search Ticker Symbol (e.g. AAPL, NVDA, TSLA):").upper()
        
        filtered_df = df if not search_ticker else df[df["ticker"].str.contains(search_ticker)]
        st.dataframe(filtered_df, hide_index=True, use_container_width=True)

        fig_dist = px.histogram(
            df,
            x="predicted_score",
            nbins=30,
            title="Cross-Sectional Rank Score Distribution",
            color_discrete_sequence=["#4F46E5"]
        )
        st.plotly_chart(fig_dist, use_container_width=True)
