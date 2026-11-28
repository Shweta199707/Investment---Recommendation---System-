# Investment Recommendation System
Python + Pandas + Plotly + Streamlit. Computes returns, volatility, Sharpe, drawdown, trend, a 1-10 risk score and a BUY/HOLD/SELL call for NSE stocks.

Run: `pip install -r requirements.txt && python generate_data.py && streamlit run app.py`
Deploy: push to GitHub, then Streamlit Cloud -> New app -> app.py.
The bundled dataset is SIMULATED; pick "Yahoo Finance (live)" in the sidebar for real NSE data.
Files: generate_data.py (Module 1), analysis.py (Modules 2, 3, 5), app.py (Module 4).
