"""Optional Telegram alerts. Credentials come from the environment, never from the repo."""

from __future__ import annotations

import os

import pandas as pd


def format_message(df: pd.DataFrame, top: int = 5) -> str:
    """Compact plain-text digest of the day's signals."""
    date = df["date"].iloc[0]
    longs = df[df["side"] == "LONG"].nsmallest(top, "rank")
    shorts = df[df["side"] == "SHORT"].nlargest(top, "rank")

    def fmt(rows: pd.DataFrame) -> str:
        return "\n".join(f"  {r.ticker:<6} {r.sector[:18]:<18} score {r.score:+.3f}" for r in rows.itertuples())

    return (
        f"QuantRanker signals for {date}\n"
        f"Universe: {len(df)} tickers\n\n"
        f"Top longs:\n{fmt(longs)}\n\n"
        f"Top shorts:\n{fmt(shorts)}\n\n"
        "Research output, not financial advice."
    )


def send_telegram(text: str, token: str | None = None, chat_id: str | None = None) -> None:
    import requests

    token = token or os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = chat_id or os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        raise RuntimeError("Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID environment variables.")
    resp = requests.post(
        f"https://api.telegram.org/bot{token}/sendMessage",
        json={"chat_id": chat_id, "text": text},
        timeout=20,
    )
    resp.raise_for_status()
