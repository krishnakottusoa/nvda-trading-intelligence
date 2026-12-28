import os, re, math, time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
import feedparser
import requests
from dotenv import load_dotenv
from streamlit_autorefresh import st_autorefresh

load_dotenv()

st.set_page_config(page_title="NVDA Trading Intelligence", page_icon="📈", layout="wide")
TICKER = "NVDA"
REFRESH_MS = 5 * 60 * 1000

POSITIVE = {
    "beat": 2, "growth": 1, "record": 2, "strong": 1, "upgrade": 2,
    "buy": 1, "demand": 1, "datacenter": 2, "data center": 2,
    "partnership": 1, "launch": 1, "revenue": 1, "profit": 1,
    "bullish": 2, "expansion": 1, "approved": 1, "buyback": 1,
}
NEGATIVE = {
    "miss": -2, "weak": -1, "downgrade": -2, "sell": -1,
    "lawsuit": -2, "probe": -2, "ban": -2, "restriction": -2,
    "export control": -2, "shortage": -1, "delay": -1, "decline": -1,
    "fall": -1, "bearish": -2, "investigation": -2, "fine": -1,
    "competition": -1, "risk": -1,
}

NEWS_FEEDS = [
    ("Google News – NVIDIA", "https://news.google.com/rss/search?q=NVIDIA+when:7d&hl=en-US&gl=US&ceid=US:en"),
    ("Google News – NVDA stock", "https://news.google.com/rss/search?q=NVDA+stock+when:7d&hl=en-US&gl=US&ceid=US:en"),
    ("Google News – AI chips", "https://news.google.com/rss/search?q=NVIDIA+AI+chips+data+center+when:7d&hl=en-US&gl=US&ceid=US:en"),
]

def sentiment(text):
    s = (text or "").lower()
    score = 0
    for word, value in POSITIVE.items():
        if word in s:
            score += value
    for word, value in NEGATIVE.items():
        if word in s:
            score += value
    score = max(-10, min(10, score))
    label = "Bullish" if score >= 2 else ("Bearish" if score <= -2 else "Neutral")
    impact = "High" if abs(score) >= 4 else ("Medium" if abs(score) >= 2 else "Low")
    return score, label, impact

@st.cache_data(ttl=REFRESH_MS // 1000, show_spinner=False)
def load_news():
    rows, seen = [], set()
    for source, url in NEWS_FEEDS:
        try:
            feed = feedparser.parse(url)
            for entry in feed.entries:
                title = entry.get("title", "").strip()
                link = entry.get("link", "")
                key = re.sub(r"\W+", "", title.lower())
                if not title or key in seen:
                    continue
                seen.add(key)
                summary = re.sub("<[^>]+>", " ", entry.get("summary", "")).strip()
                published = entry.get("published", "")
                try:
                    dt = parsedate_to_datetime(published)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                except Exception:
                    dt = datetime.now(timezone.utc)
                score, label, impact = sentiment(title + " " + summary)
                rows.append({
                    "Published": dt.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                    "Source": source,
                    "Headline": title,
                    "Sentiment": label,
                    "Score": score,
                    "Impact": impact,
                    "Summary": summary[:500],
                    "Link": link,
                })
        except Exception:
            continue
    if not rows:
        return pd.DataFrame(columns=["Published","Source","Headline","Sentiment","Score","Impact","Summary","Link"])
    df = pd.DataFrame(rows).sort_values("Published", ascending=False)
    return df.head(100)

@st.cache_data(ttl=REFRESH_MS // 1000, show_spinner=False)
def load_history(period="6mo"):
    return yf.Ticker(TICKER).history(period=period, interval="1d", auto_adjust=True)

@st.cache_data(ttl=REFRESH_MS // 1000, show_spinner=False)
def load_options():
    t = yf.Ticker(TICKER)
    expiries = t.options
    all_rows = []
    for expiry in expiries:
        try:
            chain = t.option_chain(expiry)
            for side, df in [("Call", chain.calls), ("Put", chain.puts)]:
                if df is None or df.empty:
                    continue
                tmp = df.copy()
                tmp["Type"] = side
                tmp["Expiration"] = expiry
                all_rows.append(tmp)
        except Exception:
            continue
    if not all_rows:
        return pd.DataFrame(), list(expiries)
    return pd.concat(all_rows, ignore_index=True), list(expiries)

def add_indicators(hist):
    if hist.empty:
        return hist
    x = hist.copy()
    x["SMA20"] = x["Close"].rolling(20).mean()
    x["SMA50"] = x["Close"].rolling(50).mean()
    delta = x["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = -delta.clip(upper=0).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    x["RSI14"] = 100 - (100 / (1 + rs))
    ema12 = x["Close"].ewm(span=12, adjust=False).mean()
    ema26 = x["Close"].ewm(span=26, adjust=False).mean()
    x["MACD"] = ema12 - ema26
    x["MACD_Signal"] = x["MACD"].ewm(span=9, adjust=False).mean()
    return x

def bs_greeks(S, K, T, r, sigma, option_type):
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return (np.nan, np.nan, np.nan, np.nan)
    d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    pdf = math.exp(-0.5*d1*d1) / math.sqrt(2*math.pi)
    cdf1 = 0.5 * (1 + math.erf(d1 / math.sqrt(2)))
    cdf2 = 0.5 * (1 + math.erf(d2 / math.sqrt(2)))
    gamma = pdf / (S * sigma * math.sqrt(T))
    vega = S * pdf * math.sqrt(T) / 100
    if option_type == "Call":
        delta = cdf1
        theta = (-(S*pdf*sigma)/(2*math.sqrt(T)) - r*K*math.exp(-r*T)*cdf2) / 365
    else:
        delta = cdf1 - 1
        theta = (-(S*pdf*sigma)/(2*math.sqrt(T)) + r*K*math.exp(-r*T)*(1-cdf2)) / 365
    return delta, gamma, theta, vega

def enrich_options(opts, spot, rate):
    if opts.empty or not spot:
        return opts
    x = opts.copy()
    now = pd.Timestamp.now(tz="UTC").normalize()
    def greeks(row):
        try:
            exp = pd.Timestamp(row["Expiration"], tz="UTC")
            T = max((exp - now).total_seconds() / (365.25*24*3600), 1/(365.25*24*3600))
            iv = float(row.get("impliedVolatility", np.nan))
            return bs_greeks(float(spot), float(row["strike"]), T, rate, iv, row["Type"])
        except Exception:
            return (np.nan, np.nan, np.nan, np.nan)
    vals = x.apply(greeks, axis=1, result_type="expand")
    vals.columns = ["Delta_est","Gamma_est","Theta_est","Vega_est"]
    x = pd.concat([x.reset_index(drop=True), vals], axis=1)
    for c in ["bid","ask","lastPrice","impliedVolatility","volume","openInterest","strike"]:
        if c in x:
            x[c] = pd.to_numeric(x[c], errors="coerce")
    x["Mid"] = (x["bid"] + x["ask"]) / 2
    x["SpreadPct"] = np.where(x["Mid"] > 0, (x["ask"]-x["bid"])/x["Mid"]*100, np.nan)
    x["Vol/OI"] = np.where(x["openInterest"] > 0, x["volume"]/x["openInterest"], np.nan)
    return x

def get_openai_summary(news_df):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or news_df.empty:
        return None
    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
        items = news_df.head(15)[["Published","Headline","Sentiment","Impact"]].to_dict("records")
        response = client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
            temperature=0.2,
            messages=[
                {"role":"system","content":"You are a cautious financial-news research assistant. Summarize only the supplied headlines. Separate facts from interpretation. Do not give personalized financial advice or claim certainty. Highlight contradictory evidence and event risks."},
                {"role":"user","content":"Analyze these recent NVIDIA headlines. Give: (1) concise summary, (2) bullish drivers, (3) bearish risks, (4) what to verify before an options trade. Headlines: " + str(items)}
            ],
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"AI summary unavailable: {e}"

# Refresh every five minutes while the dashboard is open.
st_autorefresh(interval=REFRESH_MS, key="nvda_refresh")
st.title("🟢 NVDA Trading Intelligence")
st.caption("NVIDIA-only news, market and options research | Auto-refresh: every 5 minutes")
st.warning("Research tool only. Data from free sources may be delayed, incomplete or rate-limited. No trade execution is enabled. Estimated Greeks are model calculations, not broker quotes.")

with st.sidebar:
    st.header("Controls")
    st.write("**Ticker:** NVDA")
    rate = st.number_input("Risk-free rate (annual %)", min_value=0.0, max_value=15.0, value=4.0, step=0.25) / 100
    min_oi = st.number_input("Minimum open interest", min_value=0, value=100, step=50)
    min_volume = st.number_input("Minimum option volume", min_value=0, value=10, step=10)
    side_filter = st.selectbox("Option type", ["Both", "Call", "Put"])
    max_spread = st.slider("Maximum bid/ask spread (%)", 0, 200, 50)
    st.caption("Add OPENAI_API_KEY to .env to enable LLM news summaries.")

news = load_news()
hist = add_indicators(load_history())
opts_raw, expiries = load_options()

spot = float(hist["Close"].dropna().iloc[-1]) if not hist.empty else None
opts = enrich_options(opts_raw, spot, rate) if spot else pd.DataFrame()

# Header metrics
m1, m2, m3, m4 = st.columns(4)
if spot:
    prev = float(hist["Close"].dropna().iloc[-2]) if len(hist) > 1 else spot
    change = (spot / prev - 1) * 100 if prev else 0
    m1.metric("Last daily close", f"${spot:,.2f}", f"{change:+.2f}%")
else:
    m1.metric("Last daily close", "Unavailable")
bull = int((news["Sentiment"] == "Bullish").sum()) if not news.empty else 0
bear = int((news["Sentiment"] == "Bearish").sum()) if not news.empty else 0
m2.metric("News headlines", len(news))
m3.metric("Bullish / bearish", f"{bull} / {bear}")
m4.metric("Option expirations", len(expiries))

tab1, tab2, tab3, tab4 = st.tabs(["📰 News Intelligence", "📊 Stock Analysis", "🧩 Options Scanner", "🧠 AI Briefing"])

with tab1:
    st.subheader("Latest NVIDIA news")
    if news.empty:
        st.info("No headlines loaded. Check internet access or try again later.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            sent_filter = st.multiselect("Sentiment filter", ["Bullish","Neutral","Bearish"], default=["Bullish","Neutral","Bearish"])
        with c2:
            impact_filter = st.multiselect("Impact filter", ["High","Medium","Low"], default=["High","Medium","Low"])
        view = news[news["Sentiment"].isin(sent_filter) & news["Impact"].isin(impact_filter)]
        for _, row in view.head(35).iterrows():
            with st.container(border=True):
                st.markdown(f"**[{row['Headline']}]({row['Link']})**")
                st.caption(f"{row['Published']} · {row['Source']} · {row['Sentiment']} ({row['Score']:+}) · {row['Impact']} impact")
                if row["Summary"]:
                    st.write(row["Summary"])

with tab2:
    st.subheader("NVDA price and technical indicators")
    if hist.empty:
        st.error("Price history unavailable from Yahoo Finance.")
    else:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist.index, y=hist["Close"], name="Close", line=dict(width=2)))
        fig.add_trace(go.Scatter(x=hist.index, y=hist["SMA20"], name="SMA 20"))
        fig.add_trace(go.Scatter(x=hist.index, y=hist["SMA50"], name="SMA 50"))
        fig.update_layout(height=450, template="plotly_dark", xaxis_title="Date", yaxis_title="USD", legend=dict(orientation="h"))
        st.plotly_chart(fig, use_container_width=True)
        a,b,c = st.columns(3)
        latest = hist.iloc[-1]
        a.metric("RSI (14)", f"{latest['RSI14']:.1f}" if pd.notna(latest["RSI14"]) else "N/A")
        b.metric("MACD", f"{latest['MACD']:.3f}" if pd.notna(latest["MACD"]) else "N/A")
        trend = "Above SMA20" if latest["Close"] > latest["SMA20"] else "Below SMA20"
        c.metric("Price vs SMA20", trend)

with tab3:
    st.subheader("Options chain scanner — all available expirations")
    if opts.empty:
        st.info("Options data unavailable. Yahoo Finance may not return a chain at this time.")
    else:
        filt = opts.copy()
        if side_filter != "Both":
            filt = filt[filt["Type"] == side_filter]
        filt = filt[(filt["openInterest"].fillna(0) >= min_oi) & (filt["volume"].fillna(0) >= min_volume)]
        filt = filt[(filt["SpreadPct"].fillna(999) <= max_spread)]
        exp_choice = st.multiselect("Expiration dates", expiries, default=expiries)
        filt = filt[filt["Expiration"].isin(exp_choice)]
        cols = ["Type","Expiration","strike","bid","ask","Mid","lastPrice","impliedVolatility","volume","openInterest","SpreadPct","Delta_est","Gamma_est","Theta_est","Vega_est"]
        cols = [c for c in cols if c in filt.columns]
        st.caption(f"{len(filt):,} contracts match your filters. Greeks are Black–Scholes estimates using the entered risk-free rate.")
        st.dataframe(filt[cols].sort_values(["Expiration","Type","strike"]), use_container_width=True, hide_index=True)
        if not filt.empty:
            st.download_button("Download filtered options CSV", filt[cols].to_csv(index=False), "nvda_options.csv", "text/csv")
        st.markdown("**Scanner reminders**")
        st.write("- Compare implied volatility with its own historical range; high IV can make long options expensive.")
        st.write("- Check bid/ask spread and open interest before considering liquidity.")
        st.write("- Review earnings and other scheduled events before selecting an expiration.")
        st.write("- Volume/open-interest ratios are context, not proof of institutional positioning.")

with tab4:
    st.subheader("AI news briefing")
    if st.button("Generate / refresh AI briefing", type="primary"):
        with st.spinner("Analyzing recent headlines..."):
            st.session_state["ai_brief"] = get_openai_summary(news)
    if "ai_brief" in st.session_state:
        st.markdown(st.session_state["ai_brief"])
    elif not os.getenv("OPENAI_API_KEY"):
        st.info("Add your OpenAI API key to the .env file and restart the app to enable LLM-generated news analysis. Basic sentiment labels are available in the News Intelligence tab.")
    else:
        st.info("Select Generate / refresh AI briefing to analyze the latest headlines.")

st.divider()
st.caption(f"Last dashboard render: {datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %Z')} · Educational research only; verify all data with your broker before trading.")
