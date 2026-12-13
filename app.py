"""QuantRanker dashboard.   Run:  streamlit run app.py"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from quantranker.report import LABELS, render_summary

ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="QuantRanker", page_icon="📈", layout="wide")

# ---------------------------------------------------------------- sidebar
st.sidebar.title("QuantRanker")
results_dir = ROOT / st.sidebar.selectbox(
    "Results folder", ["results", "results_demo"], help="`results_demo` is synthetic data."
)
signals_path = ROOT / st.sidebar.text_input("Signals file", "data/latest_signals.csv")
st.sidebar.caption("Research software. Not financial advice. Past results do not predict the future.")


@st.cache_data(ttl=300)
def load_signals(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data(ttl=300)
def load_metrics(path: str, mtime: float) -> dict:
    return json.loads(Path(path).read_text())


def _cached(loader, path: Path):
    return loader(str(path), path.stat().st_mtime)


st.title("📈 QuantRanker")
st.caption("Cross-sectional stock ranking · LightGBM LambdaRank · purged walk-forward validation")
tab_sig, tab_res, tab_how = st.tabs(["Today's signals", "Research results", "How it works"])

# ---------------------------------------------------------------- signals
with tab_sig:
    if not signals_path.exists():
        st.info("No signals yet. Run `python -m quantranker signals` and refresh this page.")
    else:
        df = _cached(load_signals, signals_path).sort_values("rank")
        longs = df[df["side"] == "LONG"]
        shorts = df[df["side"] == "SHORT"].sort_values("rank", ascending=False)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Signal date", str(df["date"].iloc[0]))
        c2.metric("Universe", f"{len(df)} tickers")
        c3.metric("Top long", df.iloc[0]["ticker"])
        c4.metric("Top short", df.iloc[-1]["ticker"])

        left, right = st.columns(2)
        cols = ["rank", "ticker", "sector", "score", "weight", "beta"]
        for col, title, rows, scale in (
            (left, "Long book", longs, "Greens"),
            (right, "Short book", shorts, "Reds"),
        ):
            with col:
                st.subheader(title)
                st.dataframe(rows[cols], hide_index=True, width="stretch")
                fig = px.bar(rows, x="ticker", y="score", color="score", color_continuous_scale=scale)
                fig.update_layout(coloraxis_showscale=False, height=260, margin=dict(t=10, b=10))
                st.plotly_chart(fig, width="stretch")

        st.subheader("Whole universe")
        query = st.text_input("Filter by ticker or sector", "").strip().upper()
        view = df
        if query:
            m = df["ticker"].str.upper().str.contains(query, regex=False) | df["sector"].str.upper().str.contains(
                query, regex=False
            )
            view = df[m]
        st.dataframe(view, hide_index=True, width="stretch")
        fig = px.histogram(df, x="score", nbins=30, color_discrete_sequence=["#4F46E5"])
        fig.update_layout(height=260, margin=dict(t=10, b=10), xaxis_title="Predicted score")
        st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- research
with tab_res:
    mpath = results_dir / "metrics.json"
    if not mpath.exists():
        st.info(f"No results in `{results_dir.name}/`. Run `python -m quantranker run` (or `demo`).")
    else:
        metrics = _cached(load_metrics, mpath)
        if results_dir.name == "results_demo" or metrics["meta"].get("placebo"):
            st.warning("Synthetic or placebo run: validates the machinery, says nothing about markets.")
        st.markdown(render_summary(metrics))
        for name in ("equity", "ic"):
            if (results_dir / f"{name}.png").exists():
                st.image(str(results_dir / f"{name}.png"), width="stretch")
        a, b = st.columns(2)
        for col, name in ((a, "deciles"), (b, "importance")):
            if (results_dir / f"{name}.png").exists():
                col.image(str(results_dir / f"{name}.png"), width="stretch")
        sig = metrics["signals"]
        st.caption(
            "Signals compared: " + ", ".join(LABELS[k] for k in sig) + ". IC = daily Spearman rank correlation."
        )

# ---------------------------------------------------------------- method
with tab_how:
    st.markdown(
        """
**Problem framing.** Every trading day is one ranking query: order today's stocks by expected
relative performance over the next 10 days. LightGBM's `lambdarank` objective optimises NDCG.

**Targets are neutral.** Forward return minus `beta × market return`, demeaned within sector, then
ranked. The model is not rewarded for owning high-beta stocks in a bull market.

**Timing.** Signal at the close of day *t*, trade at the close of *t+1*, exit at *t+1+10*.
Features use data ≤ *t*; a unit test recomputes them on truncated and scrambled futures.

**Validation.** Expanding-window walk-forward, with the last 11 days before each test block purged so
no training label overlaps the test period. Early stopping uses a separately purged validation slice.

**Portfolio.** Top/bottom decile inside every sector, beta-neutralised, 10-day rebalance, 10 bps
per unit traded plus 50 bps/yr borrow on shorts.

**Known limits.** Survivorship bias (today's large caps), linear costs, no market impact, no
point-in-time fundamentals.
"""
    )
