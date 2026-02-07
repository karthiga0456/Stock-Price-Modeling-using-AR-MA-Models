# Stock Price Modeling using AR & MA Models

This Streamlit app demonstrates autoregressive (AR) and moving average (MA) modeling on historical stock closing prices.

Files:
- `app.py` — main Streamlit application
- `sample_data.csv` — small example dataset to test the app
- `requirements.txt` — Python dependencies

Quick start

1. Create and activate a Python environment (recommended).

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the app:

```bash
streamlit run app.py
```

4. In the Streamlit sidebar upload `sample_data.csv` or your own CSV with `Date` and `Close` columns.

Notes
- The app provides ACF/PACF plots, fits AR (`AutoReg`) or MA (`ARIMA(0,0,q)`) models, shows AIC/BIC, and displays residual diagnostics.
- For small datasets some model orders may be invalid — the app will show an error message in that case.
