"""
Investment Recommendation System
--------------------------------
Collects stock data, analyses risk and return, gives a BUY / HOLD / SELL
recommendation, shows a dashboard and creates a PDF report.
For educational purposes only. Not financial advice.
"""

from datetime import date

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from fpdf import FPDF

st.set_page_config(page_title="Investment Recommendation System", layout="wide")

# ----------------------------------------------------------------------------
# SETTINGS
# ----------------------------------------------------------------------------
STOCKS = {
    "Reliance Industries": "RELIANCE.NS",
    "TCS": "TCS.NS",
    "Infosys": "INFY.NS",
    "HDFC Bank": "HDFCBANK.NS",
    "ICICI Bank": "ICICIBANK.NS",
    "ITC": "ITC.NS",
    "State Bank of India": "SBIN.NS",
    "Larsen & Toubro": "LT.NS",
    "Hindustan Unilever": "HINDUNILVR.NS",
    "Bharti Airtel": "BHARTIARTL.NS",
}
MARKET_INDEX = "^NSEI"  # Nifty 50
RISK_FREE = 0.06  # 6% a year, like a bank deposit
TRADING_DAYS = 252
PERIOD_DAYS = {"1y": 252, "2y": 504, "3y": 756, "5y": 1260}


# ----------------------------------------------------------------------------
# MODULE 1: DATA COLLECTION
# ----------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def load_prices(ticker, period):
    """Download closing prices from Yahoo Finance. Returns None if it fails."""
    try:
        df = yf.download(ticker, period=period, auto_adjust=True, progress=False)
        if df is None or df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        close = df["Close"].dropna()
        close.index = pd.to_datetime(close.index)
        close.name = ticker
        return close if len(close) > 60 else None
    except Exception:
        return None


def demo_prices(ticker, period):
    """Simulated prices, used only if the internet download fails."""
    n = PERIOD_DAYS[period]
    seed = sum(ord(c) for c in ticker)
    rng = np.random.default_rng(seed)
    drift = 0.0001 + (seed % 7) * 0.00012 - 0.0002
    vol = 0.009 + (seed % 5) * 0.003
    rets = rng.normal(drift, vol, n)
    prices = 1000 * np.cumprod(1 + rets)
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    return pd.Series(prices, index=idx, name=ticker)


# ----------------------------------------------------------------------------
# MODULE 2: INVESTMENT ANALYSIS
# ----------------------------------------------------------------------------
def analyze(close):
    """Calculate return, risk and trend numbers for one stock."""
    daily = close.pct_change().dropna()
    annual_return = daily.mean() * TRADING_DAYS
    volatility = daily.std() * np.sqrt(TRADING_DAYS)
    sharpe = (annual_return - RISK_FREE) / volatility if volatility > 0 else 0
    ma50 = close.rolling(50).mean().iloc[-1]
    ma200 = close.rolling(200).mean().iloc[-1]
    drawdown = (close / close.cummax() - 1).min()
    total_return = close.iloc[-1] / close.iloc[0] - 1
    return {
        "last_price": float(close.iloc[-1]),
        "total_return": float(total_return),
        "annual_return": float(annual_return),
        "volatility": float(volatility),
        "sharpe": float(sharpe),
        "ma50": float(ma50),
        "ma200": float(ma200),
        "drawdown": float(drawdown),
    }


# ----------------------------------------------------------------------------
# MODULE 3: RECOMMENDATION SYSTEM  (simple points system)
# ----------------------------------------------------------------------------
def recommend(m):
    score = 0
    reasons = []

    # Market trend
    if m["ma50"] > m["ma200"]:
        score += 2
        reasons.append("Uptrend (50-day average is above 200-day average)")
    else:
        score -= 2
        reasons.append("Downtrend (50-day average is below 200-day average)")

    # Historical performance
    if m["annual_return"] > 0.12:
        score += 2
        reasons.append("Strong yearly return (above 12%)")
    elif m["annual_return"] < 0:
        score -= 2
        reasons.append("Negative yearly return")
    else:
        reasons.append("Average yearly return")

    # Return for the risk taken
    if m["sharpe"] > 0.5:
        score += 1
        reasons.append("Good return for the risk taken (Sharpe above 0.5)")

    # Big falls
    if m["drawdown"] < -0.35:
        score -= 1
        reasons.append("Had a big fall of more than 35% from its peak")

    # Risk score
    if m["volatility"] < 0.20:
        risk = "Low"
    elif m["volatility"] < 0.35:
        risk = "Medium"
    else:
        risk = "High"
    reasons.append(f"{risk} risk (price swings {m['volatility'] * 100:.0f}% a year)")

    action = "BUY" if score >= 3 else "HOLD" if score >= 0 else "SELL"
    return action, risk, score, "; ".join(reasons)


ICON = {"BUY": "🟢 BUY", "HOLD": "🟡 HOLD", "SELL": "🔴 SELL"}
COLOR = {"BUY": "green", "HOLD": "orange", "SELL": "red"}


# ----------------------------------------------------------------------------
# MODULE 5: REPORT GENERATION
# ----------------------------------------------------------------------------
def clean(text):
    """The PDF library only likes simple characters."""
    return str(text).encode("latin-1", "replace").decode("latin-1")


def make_pdf(table, portfolio, period):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 12, "Investment Recommendation Report", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, clean(f"Date: {date.today()}   |   Data period: {period}"),
             new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    # 1. Investment summary
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "1. Investment Summary", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "B", 9)
    widths = [42, 28, 28, 24, 26, 28]
    heads = ["Stock", "Return/yr %", "Risk/yr %", "Sharpe", "Risk level", "Action"]
    for w, h in zip(widths, heads):
        pdf.cell(w, 7, h, border=1)
    pdf.ln()
    pdf.set_font("Helvetica", "", 9)
    for _, r in table.iterrows():
        row = [r["Stock"], f"{r['Return %']:.1f}", f"{r['Risk %']:.1f}",
               f"{r['Sharpe']:.2f}", r["Risk Level"], r["Action"]]
        for w, v in zip(widths, row):
            pdf.cell(w, 7, clean(v), border=1)
        pdf.ln()
    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(0, 6, "Why each stock got its rating:", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    for _, r in table.iterrows():
        pdf.multi_cell(0, 5, clean(f"- {r['Stock']} ({r['Action']}): {r['Reason']}"),
                       new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    # 2. Portfolio insights
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "2. Portfolio Insights", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    if portfolio:
        pdf.multi_cell(0, 6, clean(
            f"Portfolio return: {portfolio['ret'] * 100:.1f}% a year. "
            f"Portfolio risk: {portfolio['vol'] * 100:.1f}% a year. "
            f"Sharpe ratio: {portfolio['sharpe']:.2f}. "
            f"Worst fall from a peak: {portfolio['dd'] * 100:.1f}%."),
            new_x="LMARGIN", new_y="NEXT")
    else:
        pdf.multi_cell(0, 6, "Not enough data for a portfolio.", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    # 3. Risk analysis
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "3. Risk Analysis", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    counts = table["Risk Level"].value_counts()
    for level in ["Low", "Medium", "High"]:
        pdf.cell(0, 6, clean(f"{level} risk stocks: {int(counts.get(level, 0))}"),
                 new_x="LMARGIN", new_y="NEXT")
    riskiest = table.sort_values("Risk %", ascending=False).iloc[0]
    safest = table.sort_values("Risk %").iloc[0]
    pdf.multi_cell(0, 6, clean(
        f"Riskiest stock: {riskiest['Stock']} ({riskiest['Risk %']:.1f}%). "
        f"Safest stock: {safest['Stock']} ({safest['Risk %']:.1f}%)."),
        new_x="LMARGIN", new_y="NEXT")
    pdf.ln(5)
    pdf.set_font("Helvetica", "I", 8)
    pdf.multi_cell(0, 5, "Disclaimer: This report is for educational purposes only "
                   "and is not financial advice.", new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())


# ----------------------------------------------------------------------------
# SIDEBAR  (what the user chooses)
# ----------------------------------------------------------------------------
st.title("📈 Investment Recommendation System")
st.caption("Pick stocks on the left. The app analyses risk and return and says BUY, HOLD or SELL. "
           "Educational project, not financial advice.")

st.sidebar.header("Choose your options")
chosen_names = st.sidebar.multiselect(
    "Stocks to analyse", list(STOCKS.keys()),
    default=["Reliance Industries", "TCS", "Infosys", "HDFC Bank", "ITC"])
custom = st.sidebar.text_input("Add your own ticker (optional)", placeholder="e.g. WIPRO.NS or AAPL")
period = st.sidebar.selectbox("How much history?", list(PERIOD_DAYS.keys()), index=2)
use_demo = st.sidebar.checkbox("Use demo (simulated) data", value=False,
                               help="Tick this only if the internet download fails.")

tickers = {STOCKS[n]: n for n in chosen_names}
if custom.strip():
    tickers[custom.strip().upper()] = custom.strip().upper()

if not tickers:
    st.info("👈 Please choose at least one stock in the sidebar.")
    st.stop()

# ----------------------------------------------------------------------------
# LOAD + ANALYSE
# ----------------------------------------------------------------------------
closes, rows, failed = {}, [], []
with st.spinner("Collecting financial data..."):
    for tk, name in tickers.items():
        series = demo_prices(tk, period) if use_demo else load_prices(tk, period)
        if series is None:
            failed.append(name)
            continue
        closes[tk] = series
        m = analyze(series)
        action, risk, score, reason = recommend(m)
        rows.append({
            "Stock": name, "Ticker": tk, "Price": m["last_price"],
            "Total Return %": m["total_return"] * 100,
            "Return %": m["annual_return"] * 100,
            "Risk %": m["volatility"] * 100,
            "Sharpe": m["sharpe"],
            "Max Fall %": m["drawdown"] * 100,
            "Risk Level": risk, "Score": score,
            "Action": action, "Reason": reason,
        })

if use_demo:
    st.warning("⚠️ Showing DEMO data (simulated). Not real market prices.")
if failed:
    st.warning("Could not download: " + ", ".join(failed) +
               ". Check the ticker spelling, or tick 'Use demo data' in the sidebar.")
if not rows:
    st.error("No data could be loaded. Tick 'Use demo data' in the sidebar, or try again in a minute.")
    st.stop()

table = pd.DataFrame(rows)
prices = pd.concat(closes.values(), axis=1).dropna()
portfolio_stats = None

tab1, tab2, tab3, tab4 = st.tabs(
    ["📋 Recommendations", "📊 Charts & Trends", "💼 Portfolio", "📄 Report"])

# ----------------------------------------------------------------------------
# TAB 1: RECOMMENDATIONS
# ----------------------------------------------------------------------------
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Stocks analysed", len(table))
    c2.metric("🟢 BUY", int((table["Action"] == "BUY").sum()))
    c3.metric("🟡 HOLD", int((table["Action"] == "HOLD").sum()))
    c4.metric("🔴 SELL", int((table["Action"] == "SELL").sum()))

    show = table[["Stock", "Price", "Return %", "Risk %", "Sharpe",
                  "Max Fall %", "Risk Level", "Action"]].copy()
    show["Action"] = show["Action"].map(ICON)
    st.dataframe(
        show, hide_index=True, use_container_width=True,
        column_config={
            "Price": st.column_config.NumberColumn(format="%.2f"),
            "Return %": st.column_config.NumberColumn("Return / year %", format="%.1f"),
            "Risk %": st.column_config.NumberColumn("Risk / year %", format="%.1f"),
            "Sharpe": st.column_config.NumberColumn(format="%.2f"),
            "Max Fall %": st.column_config.NumberColumn(format="%.1f"),
        })

    st.subheader("Why did each stock get its rating?")
    for _, r in table.iterrows():
        st.markdown(f"**{r['Stock']}** → :{COLOR[r['Action']]}[**{r['Action']}**] "
                    f"(score {r['Score']})  \n{r['Reason']}")

    with st.expander("How does the recommendation work?"):
        st.markdown("""
Each stock starts at 0 points.
- **+2** if the 50-day average price is above the 200-day average (uptrend), **-2** if below
- **+2** if yearly return is above 12%, **-2** if it is negative
- **+1** if Sharpe ratio is above 0.5 (good return for the risk)
- **-1** if it once fell more than 35% from its peak

**3 or more = BUY, 0 to 2 = HOLD, below 0 = SELL.**

Risk level uses volatility (how much the price jumps around in a year):
under 20% = Low, 20-35% = Medium, above 35% = High.
""")

# ----------------------------------------------------------------------------
# TAB 2: CHARTS
# ----------------------------------------------------------------------------
with tab2:
    st.subheader("Price trend of one stock")
    pick = st.selectbox("Choose a stock", table["Stock"].tolist())
    tk = table.loc[table["Stock"] == pick, "Ticker"].iloc[0]
    s = closes[tk]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=s.index, y=s.values, name="Price"))
    fig.add_trace(go.Scatter(x=s.index, y=s.rolling(50).mean(), name="50-day average"))
    fig.add_trace(go.Scatter(x=s.index, y=s.rolling(200).mean(), name="200-day average"))
    fig.update_layout(title=f"{pick} price and trend lines", height=420,
                      legend=dict(orientation="h"))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Stock comparison (all start at 100)")
    rebased = prices / prices.iloc[0] * 100
    rebased.columns = [tickers.get(c, c) for c in rebased.columns]
    st.plotly_chart(px.line(rebased, labels={"value": "Growth of 100", "index": "Date",
                                             "variable": "Stock"}, height=420),
                    use_container_width=True)

    st.subheader("Risk vs Return")
    fig2 = px.scatter(table, x="Risk %", y="Return %", text="Stock", color="Action",
                      color_discrete_map={"BUY": "green", "HOLD": "orange", "SELL": "red"},
                      height=420)
    fig2.update_traces(textposition="top center", marker_size=14)
    st.plotly_chart(fig2, use_container_width=True)
    st.caption("Best spot = top-left (high return, low risk).")

    st.subheader("Overall market trend (Nifty 50)")
    mkt = demo_prices(MARKET_INDEX, period) if use_demo else load_prices(MARKET_INDEX, period)
    if mkt is not None:
        up = mkt.rolling(50).mean().iloc[-1] > mkt.rolling(200).mean().iloc[-1]
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(x=mkt.index, y=mkt.values, name="Nifty 50"))
        fig3.add_trace(go.Scatter(x=mkt.index, y=mkt.rolling(50).mean(), name="50-day average"))
        fig3.add_trace(go.Scatter(x=mkt.index, y=mkt.rolling(200).mean(), name="200-day average"))
        fig3.update_layout(height=380, legend=dict(orientation="h"))
        st.plotly_chart(fig3, use_container_width=True)
        st.info("Market trend: " + ("📈 UPTREND" if up else "📉 DOWNTREND"))
    else:
        st.info("Market index data not available right now.")

# ----------------------------------------------------------------------------
# TAB 3: PORTFOLIO
# ----------------------------------------------------------------------------
with tab3:
    st.subheader("Build your portfolio")
    st.write("Type how much % you would put in each stock. We fix it to 100% for you.")
    cols = st.columns(min(len(table), 4))
    raw = {}
    for i, (_, r) in enumerate(table.iterrows()):
        raw[r["Ticker"]] = cols[i % len(cols)].number_input(
            r["Stock"], min_value=0.0, max_value=100.0,
            value=round(100 / len(table), 1), step=5.0, key=f"w_{r['Ticker']}")
    total = sum(raw.values())
    if total <= 0:
        st.warning("Put at least a little weight in one stock.")
    else:
        w = pd.Series({k: v / total for k, v in raw.items()})
        rets = prices.pct_change().dropna()
        port = (rets[w.index] * w).sum(axis=1)
        growth = (1 + port).cumprod() * 100
        p_ret = port.mean() * TRADING_DAYS
        p_vol = port.std() * np.sqrt(TRADING_DAYS)
        p_sharpe = (p_ret - RISK_FREE) / p_vol if p_vol > 0 else 0
        p_dd = (growth / growth.cummax() - 1).min()
        portfolio_stats = {"ret": p_ret, "vol": p_vol, "sharpe": p_sharpe, "dd": p_dd}

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Return / year", f"{p_ret * 100:.1f}%")
        m2.metric("Risk / year", f"{p_vol * 100:.1f}%")
        m3.metric("Sharpe ratio", f"{p_sharpe:.2f}")
        m4.metric("Worst fall", f"{p_dd * 100:.1f}%")

        left, right = st.columns(2)
        pie = px.pie(names=[tickers.get(k, k) for k in w.index], values=w.values,
                     title="Where your money goes")
        left.plotly_chart(pie, use_container_width=True)
        right.plotly_chart(px.line(growth, title="Portfolio growth (starts at 100)",
                                   labels={"value": "Value", "index": "Date"})
                           .update_layout(showlegend=False),
                           use_container_width=True)

        st.subheader("Portfolio insights")
        best = table.sort_values("Return %", ascending=False).iloc[0]
        high = [tickers.get(k, k) for k in w.index
                if table.loc[table["Ticker"] == k, "Risk Level"].iloc[0] == "High" and w[k] > 0.3]
        st.write(f"- Best performer in your list: **{best['Stock']}** ({best['Return %']:.1f}% a year).")
        if high:
            st.write("- ⚠️ More than 30% of your money is in a HIGH risk stock: " + ", ".join(high))
        if len(w[w > 0]) < 3:
            st.write("- ⚠️ Your portfolio has fewer than 3 stocks. Spreading money across more stocks lowers risk.")
        if not high and len(w[w > 0]) >= 3:
            st.write("- ✅ Your portfolio looks reasonably spread out.")

# ----------------------------------------------------------------------------
# TAB 4: REPORT
# ----------------------------------------------------------------------------
with tab4:
    st.subheader("Download your report")
    st.write("The PDF has three parts: Investment Summary, Portfolio Insights and Risk Analysis.")
    pdf_bytes = make_pdf(table, portfolio_stats, period)
    st.download_button("📥 Download PDF report", data=pdf_bytes,
                       file_name="investment_report.pdf", mime="application/pdf")
    st.download_button("📥 Download table as CSV",
                       data=table.drop(columns=["Reason"]).to_csv(index=False),
                       file_name="recommendations.csv", mime="text/csv")

st.divider()
st.caption("Educational project only. Not financial advice. Data: Yahoo Finance.")
