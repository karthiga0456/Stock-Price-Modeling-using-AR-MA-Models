import io
from typing import Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from sklearn.metrics import mean_squared_error


def load_data(uploaded_file) -> pd.DataFrame:
    try:
        df = pd.read_csv(uploaded_file)
    except Exception as e:
        raise ValueError(f"Could not read CSV: {e}")
    return df


def preprocess(df: pd.DataFrame) -> pd.Series:
    if 'Close' in df.columns:
        series = df[['Date', 'Close']].copy()
    elif 'close' in df.columns:
        series = df[['Date', 'close']].rename(columns={'close': 'Close'})
    else:
        # try to infer last numeric column
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if not numeric_cols:
            raise ValueError('No numeric column found to use as Close price.')
        series = df[[ 'Date', numeric_cols[-1] ]].rename(columns={numeric_cols[-1]: 'Close'})

    # Parse dates
    try:
        series['Date'] = pd.to_datetime(series['Date'])
    except Exception as e:
        raise ValueError(f"Could not parse 'Date' column to datetime: {e}")

    series = series.dropna(subset=['Close']).set_index('Date').sort_index()
    # Ensure float
    series['Close'] = pd.to_numeric(series['Close'], errors='coerce')
    series = series.dropna()
    if series.empty:
        raise ValueError('No valid Close price data available after preprocessing.')
    return series['Close']


def plot_series(series: pd.Series):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(series.index, series.values, label='Close')
    ax.set_title('Stock Closing Prices')
    ax.set_xlabel('Date')
    ax.set_ylabel('Close')
    ax.grid(True)
    ax.legend()
    st.pyplot(fig)


def plot_acf_pacf(series: pd.Series, lags: int = 40):
    fig_acf = plt.figure(figsize=(9, 3))
    plot_acf(series, ax=fig_acf.add_subplot(111), lags=lags, zero=False)
    st.pyplot(fig_acf)

    fig_pacf = plt.figure(figsize=(9, 3))
    plot_pacf(series, ax=fig_pacf.add_subplot(111), lags=lags, method='ywm')
    st.pyplot(fig_pacf)


def fit_ar(series: pd.Series, p: int):
    if len(series) <= max(10, p + 2):
        raise ValueError('Dataset too small for chosen AR order.')
    model = AutoReg(series, lags=p, old_names=False)
    res = model.fit()
    return res


def fit_ma(series: pd.Series, q: int):
    if len(series) <= max(10, q + 2):
        raise ValueError('Dataset too small for chosen MA order.')
    model = ARIMA(series, order=(0, 0, q))
    res = model.fit()
    return res


def evaluate_model(res, series: pd.Series) -> Tuple[float, float, pd.Series]:
    aic = getattr(res, 'aic', np.nan)
    bic = getattr(res, 'bic', np.nan)

    # produce in-sample predictions
    try:
        start = series.index[0]
        end = series.index[-1]
        preds = res.predict(start=start, end=end)
        # align index if needed
        preds = pd.Series(preds, index=series.index)
    except Exception:
        # fallback to fittedvalues
        preds = pd.Series(res.fittedvalues, index=series.index[: len(res.fittedvalues)])

    return aic, bic, preds


def plot_actual_vs_pred(series: pd.Series, preds: pd.Series):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(series.index, series.values, label='Actual')
    ax.plot(preds.index, preds.values, label='Predicted', alpha=0.8)
    ax.set_title('Actual vs Predicted')
    ax.set_xlabel('Date')
    ax.set_ylabel('Close')
    ax.legend()
    ax.grid(True)
    st.pyplot(fig)


def plot_residuals(series: pd.Series, preds: pd.Series):
    # align lengths
    common_index = series.index.intersection(preds.index)
    resids = series.loc[common_index] - preds.loc[common_index]

    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(common_index, resids.values)
    ax.axhline(0, color='red', linestyle='--')
    ax.set_title('Residuals over Time')
    ax.set_xlabel('Date')
    ax.set_ylabel('Residual')
    ax.grid(True)
    st.pyplot(fig)

    fig2, ax2 = plt.subplots(figsize=(6, 3))
    ax2.hist(resids.values, bins=30, edgecolor='k', alpha=0.7)
    ax2.set_title('Residual Distribution')
    st.pyplot(fig2)

    st.markdown(f"**Residual mean:** {resids.mean():.6f}")
    st.markdown(f"**Residual std:** {resids.std():.6f}")


def main():
    st.title('Stock Price Modeling using AR & MA Models')

    st.sidebar.header('Upload & Model Controls')
    uploaded_file = st.sidebar.file_uploader('Upload CSV with Date and Close columns', type=['csv'])

    model_type = st.sidebar.selectbox('Model Type', ['AR', 'MA'])

    col1, col2 = st.sidebar.columns(2)
    with col1:
        p = st.sidebar.slider('AR order (p)', min_value=0, max_value=30, value=5, step=1)
    with col2:
        q = st.sidebar.slider('MA order (q)', min_value=0, max_value=30, value=2, step=1)

    acf_lags = st.sidebar.slider('ACF/PACF lags', min_value=10, max_value=100, value=40, step=1)

    if uploaded_file is None:
        st.info('Please upload a CSV file to get started.')
        st.stop()

    try:
        df = load_data(uploaded_file)
        series = preprocess(df)
    except Exception as e:
        st.error(f'Error processing file: {e}')
        st.stop()

    st.subheader('Dataset Preview (first 5 rows)')
    st.write(df.head())

    st.subheader('Closing Price Series')
    plot_series(series)

    st.subheader('ACF & PACF')
    try:
        plot_acf_pacf(series, lags=acf_lags)
    except Exception as e:
        st.error(f'Could not plot ACF/PACF: {e}')

    st.subheader('Model Fitting')
    if st.button('Fit Model'):
        try:
            if model_type == 'AR':
                res = fit_ar(series, p)
            else:
                res = fit_ma(series, q)

            aic, bic, preds = evaluate_model(res, series)

            st.markdown('**Model Summary**')
            with st.expander('Show summary'):
                st.text(res.summary().as_text())

            st.markdown(f'- **AIC:** {aic:.4f}')
            st.markdown(f'- **BIC:** {bic:.4f}')

            st.subheader('Actual vs Predicted')
            plot_actual_vs_pred(series, preds)

            st.subheader('Residual Diagnostics')
            plot_residuals(series, preds)

            # simple metric
            common_index = series.index.intersection(preds.index)
            rmse = np.sqrt(mean_squared_error(series.loc[common_index], preds.loc[common_index]))
            st.markdown(f'**RMSE:** {rmse:.6f}')

        except Exception as e:
            st.error(f'Model fitting failed: {e}')


if __name__ == '__main__':
    main()
