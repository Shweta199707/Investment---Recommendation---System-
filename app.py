import streamlit as st, plotly.express as px
import analysis as A
st.set_page_config("Investment Recommendation System", "📈", layout="wide")
st.title("📈 Investment Recommendation System")

src = st.sidebar.radio("Data source", ["Sample dataset", "Yahoo Finance (live)"])
@st.cache_data(show_spinner=True)
def get(src, tickers=None):
    return A.load_prices() if src == "Sample dataset" else A.fetch_yahoo(tickers)
allp = A.load_prices()
tick = st.sidebar.multiselect("Stocks", list(allp.columns), default=list(allp.columns))
if len(tick) < 2: st.warning("Select at least 2 stocks."); st.stop()
try: prices = get(src, tick)[tick]
except Exception as e: st.error(f"Data error: {e}"); st.stop()

m = A.metrics(prices); rec = A.recommend(m)
val, ps = A.portfolio(prices, tick)
t1, t2, t3, t4 = st.tabs(["Recommendations", "Compare & Trends", "Risk vs Return", "Portfolio & Report"])

with t1:
    c = st.columns(3)
    for col, lab in zip(c, ["BUY", "HOLD", "SELL"]):
        col.metric(lab, ", ".join(rec.index[rec.Recommendation == lab]) or "—")
    st.dataframe(rec[["Price", "Return_6M_%", "Return_1Y_%", "Volatility_%", "Sharpe", "Max_Drawdown_%", "Trend", "Risk_Score", "Risk_Level", "Score", "Recommendation"]], use_container_width=True)
    st.caption("Score = trend (±2) + 6M momentum (−2..+2) + Sharpe (±1) + risk (±1). BUY ≥ 3, SELL ≤ −2, otherwise HOLD.")
with t2:
    st.plotly_chart(px.line(prices / prices.iloc[0] * 100, title="Normalised performance (start = 100)"), use_container_width=True)
    s = st.selectbox("Trend chart", tick); d = prices[[s]].copy()
    d["SMA50"] = d[s].rolling(50).mean(); d["SMA200"] = d[s].rolling(200).mean()
    st.plotly_chart(px.line(d, title=f"{s} with 50/200-day moving averages"), use_container_width=True)
with t3:
    st.plotly_chart(px.scatter(rec.reset_index(names="Stock"), x="Volatility_%", y="Return_1Y_%", color="Recommendation", size="Risk_Score", text="Stock",
        color_discrete_map={"BUY": "green", "HOLD": "orange", "SELL": "red"}, title="Risk vs return"), use_container_width=True)
    st.plotly_chart(px.bar(rec, y="Risk_Score", color="Risk_Level", title="Risk score (1–10)"), use_container_width=True)
with t4:
    st.plotly_chart(px.line(val, title="Equal-weight portfolio (start = 100)"), use_container_width=True)
    st.write(ps)
    st.download_button("⬇️ Download report (Markdown)", A.report_md(rec, ps, tick), "investment_report.md")
st.sidebar.caption("Educational project. Not financial advice.")
