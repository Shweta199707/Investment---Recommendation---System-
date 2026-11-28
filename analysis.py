import numpy as np, pandas as pd
RF = 0.06  # assumed annual risk-free rate (India ~6%)

def load_prices(path="data/prices.csv"):
    return pd.read_csv(path, index_col=0, parse_dates=True).sort_index().ffill().dropna(how="all")

def fetch_yahoo(tickers, period="2y"):
    import yfinance as yf
    d = yf.download([t + ".NS" for t in tickers], period=period, auto_adjust=True, progress=False)["Close"]
    d.columns = [c.replace(".NS", "") for c in d.columns]
    return d.ffill().dropna(how="all")

def metrics(p):
    r = p.pct_change().dropna(); m = pd.DataFrame(index=p.columns)
    m["Price"] = p.iloc[-1]
    m["Return_6M_%"] = (p.iloc[-1] / p.iloc[-127] - 1) * 100
    m["Return_1Y_%"] = (p.iloc[-1] / p.iloc[-253] - 1) * 100
    m["Volatility_%"] = r.std() * np.sqrt(252) * 100
    m["Sharpe"] = ((1 + r.mean()) ** 252 - 1 - RF) / (r.std() * np.sqrt(252))
    m["Max_Drawdown_%"] = (p / p.cummax() - 1).min() * 100
    s50, s200 = p.rolling(50).mean().iloc[-1], p.rolling(200).mean().iloc[-1]
    px = p.iloc[-1]
    m["Trend"] = np.select([(px > s50) & (s50 > s200), (px < s50) & (s50 < s200)], ["Uptrend", "Downtrend"], "Sideways")
    # Risk score 1-10: relative rank of volatility and drawdown within the selected universe
    rk = .5 * m["Volatility_%"].rank(pct=True) + .5 * m["Max_Drawdown_%"].abs().rank(pct=True)
    m["Risk_Score"] = 1 + 9 * rk
    m["Risk_Level"] = pd.cut(m["Risk_Score"], [0, 4, 7, 10], labels=["Low", "Medium", "High"])
    return m.round(2)

def recommend(m):
    """Transparent points system: trend + 6M momentum + risk-adjusted return + risk score."""
    pts = m["Trend"].map({"Uptrend": 2, "Sideways": 0, "Downtrend": -2})
    pts = pts + np.select([m["Return_6M_%"] > 10, m["Return_6M_%"] > 0, m["Return_6M_%"] < -10], [2, 1, -2], -1)
    pts = pts + np.select([m["Sharpe"] > 0.5, m["Sharpe"] < 0], [1, -1], 0)
    pts = pts + np.select([m["Risk_Score"] <= 4, m["Risk_Score"] > 7], [1, -1], 0)
    out = m.copy(); out["Score"] = pts
    out["Recommendation"] = np.select([pts >= 3, pts <= -2], ["BUY", "SELL"], "HOLD")
    return out.sort_values("Score", ascending=False)

def portfolio(p, tickers):
    r = p[tickers].pct_change().dropna().mean(axis=1)  # equal-weight, daily rebalanced
    val = 100 * (1 + r).cumprod()
    vol = r.std() * np.sqrt(252) * 100
    ret = ((1 + r.mean()) ** 252 - 1) * 100
    return val, {"Annual Return %": round(ret, 2), "Volatility %": round(vol, 2),
                 "Sharpe": round((ret / 100 - RF) / (vol / 100), 2)}

def report_md(rec, port_stats, tickers):
    L = ["# Investment Recommendation Report", "", f"Universe: {', '.join(tickers)}", "",
         "## Recommendations", "", rec[["Price", "Return_6M_%", "Volatility_%", "Risk_Level", "Trend", "Score", "Recommendation"]].to_markdown(), "",
         "## Portfolio (equal-weight)", ""] + [f"- {k}: {v}" for k, v in port_stats.items()]
    for lab in ["BUY", "HOLD", "SELL"]:
        L += ["", f"**{lab}:** " + (", ".join(rec.index[rec.Recommendation == lab]) or "none")]
    L += ["", "## Risk analysis", "", f"Highest risk: {rec.Risk_Score.idxmax()} ({rec.Risk_Score.max()}/10). Lowest risk: {rec.Risk_Score.idxmin()} ({rec.Risk_Score.min()}/10).",
          "", "_Educational project; not financial advice._"]
    return "\n".join(L)
