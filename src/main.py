import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# 1. Select a stock and load data
ticker = "TSLA" 
print(f"Downloading data for {ticker}...")
data = yf.download(ticker, start="2024-01-01")

data.to_csv("data/tesla_stock_data.csv")
print("Data saved to data/tesla_stock_data.csv")

# 2. Feature Engineering: Predict next day's Close
# We shift the Close price by -1 so today's features align with tomorrow's price
data['Target'] = data['Close'].shift(-1)
features = ['Open', 'High', 'Low', 'Close', 'Volume']

# Drop the last row because it won't have a target (tomorrow's price isn't known)
df = data.dropna().copy()

X = df[features]
y = df['Target']

# 3. Train/Test Split (80% Train, 20% Test - keeping time order)
split = int(0.8 * len(df))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# 4. Train Random Forest Model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 5. Predict and Plot
predictions = model.predict(X_test)

plt.figure(figsize=(12, 6))
plt.plot(y_test.index, y_test.values, label="Actual Closing Price", color='blue')
plt.plot(y_test.index, predictions, label="Predicted Price", color='red', linestyle='--')
plt.title(f"{ticker} Stock Price Prediction (Short-Term)")
plt.xlabel("Date")
plt.ylabel("Price (USD)")
plt.legend()
plt.grid(True)

plt.savefig("results/prediction_plot.png")
print("Graph saved as results/prediction_plot.png")


plt.show()

print(f"Model Training Complete. Mean Absolute Error: ${mean_absolute_error(y_test, predictions):.2f}")