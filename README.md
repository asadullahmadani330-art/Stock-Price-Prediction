# 📈 Stock Price Prediction

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikit-learn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

This project focuses on analyzing historical stock market data and building a predictive model to estimate future stock price trends. The workflow includes data preprocessing, exploratory data analysis, feature engineering, and time-series-based prediction modeling.

The objective is not to "perfectly predict the market" (which is unrealistic), but to explore patterns in historical price data and evaluate how machine learning models perform on financial time series.

## 📊 Dataset

- **Source:** Yahoo Finance (via `yfinance` API)
- **Ticker:** Tesla (TSLA)
- **Period:** 2015-01-01 to 2024-12-31
- **Features:** Open, High, Low, Volume → Target: Next Day Close

## 🔧 Project Pipeline

1. **Data Download** — Fetch historical TSLA stock data using `yfinance`
2. **Preprocessing** — Select relevant features, create target variable (next-day close)
3. **Train-Test Split** — Time-based 80/20 split (preserving temporal order)
4. **Model Training** — Linear Regression
5. **Evaluation** — MAE, MSE, RMSE, R² Score
6. **Visualization** — Actual vs Predicted price chart

## 📈 Results

### Actual vs Predicted Stock Prices
![Stock Prediction](images/stock_prediction.png)

### Model Performance Metrics
![Model Metrics](images/model_metrics.png)

| Metric | Value |
|--------|-------|
| Mean Absolute Error (MAE) | 6.3263 |
| Root Mean Squared Error (RMSE) | 8.9148 |
| R² Score | 0.9767 |

## 🚀 How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Run the model
python stock_model.py
```

## 📁 Project Structure

```
├── stock_model.py        # Main model script
├── predictions.csv       # Model predictions output
├── requirements.txt      # Python dependencies
├── images/               # Visualization outputs
│   ├── stock_prediction.png
│   └── model_metrics.png
└── README.md
```

## 🛠️ Technologies Used

- **Python** — Core programming language
- **yfinance** — Yahoo Finance API for stock data
- **Pandas** — Data manipulation
- **NumPy** — Numerical computing
- **scikit-learn** — Machine learning (Linear Regression)
- **Matplotlib** — Data visualization
