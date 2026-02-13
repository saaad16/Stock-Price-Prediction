# Short-Term Stock Price Prediction (TSLA) 

**Author:** Muhammad Saad Shafqat 
**Role:** AI/ML Engineer  
**Project Status:** Completed

## 📌 Project Overview
This repository contains a short-term forecasting model for **Tesla (TSLA)** stock prices. Utilizing historical data fetched via the `yfinance` API, the project implements a **Random Forest Regressor** to predict the next day's closing price based on the previous day's market performance.

## Task Objectives
- **Data Acquisition:** Integrated the `yfinance` library to retrieve high-fidelity historical data (Open, High, Low, Close, Volume).
- **Modeling:** Developed a **Random Forest** model capable of capturing the non-linear volatility of the stock market.
- **Validation:** Visualized model performance by plotting predicted values against actual historical closing prices.

## Project Structure
A professional organization was maintained to ensure modularity and reproducibility:
```text
Stock-Price-Prediction/
├── data/               # Local CSV storage for historical market data
├── results/            # Performance visualizations and prediction plots
├── src/                
│   └── main.py         # Main modeling, training, and plotting script
├── .gitignore          # Git configuration to exclude temporary files
├── README.md           # Project documentation
└── requirements.txt    # List of required Python libraries
py -m pip install -r requirements.txt
py src/main.py

