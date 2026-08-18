import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

st.title("Microsoft Stock Price Prediction")
st.write("Stock Price Prediction using Machine Learning")

# Download Microsoft stock data
data = yf.download(
    "MSFT",
    start="2015-01-01",
    end="2026-01-01",
    auto_adjust=False
)

data = data.dropna()

# Features
features = ["Open", "High", "Low", "Close", "Volume"]

data["Tomorrow_Close"] = data["Close"].shift(-1)
data = data.dropna()

X = data[features]
y = data["Tomorrow_Close"]

# Train-test split
split_index = int(len(data) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# Model
model = LinearRegression()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Metrics
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

# Display
st.subheader("Microsoft Stock Data")
st.dataframe(data.tail(10))

st.subheader("Stock Price Chart")

fig, ax = plt.subplots()
ax.plot(data.index, data["Close"])
ax.set_xlabel("Date")
ax.set_ylabel("Closing Price")
ax.set_title("Microsoft Stock Closing Price")

st.pyplot(fig)

st.subheader("Model Evaluation")

col1, col2, col3, col4 = st.columns(4)

col1.metric("MAE", f"{mae:.2f}")
col2.metric("MSE", f"{mse:.2f}")
col3.metric("RMSE", f"{rmse:.2f}")
col4.metric("R² Score", f"{r2:.2f}")

st.subheader("Actual vs Predicted Price")

fig2, ax2 = plt.subplots()

ax2.plot(y_test.index, y_test.values, label="Actual Price")
ax2.plot(y_test.index, y_pred, label="Predicted Price")

ax2.set_xlabel("Date")
ax2.set_ylabel("Price")
ax2.set_title("Actual vs Predicted Microsoft Stock Price")
ax2.legend()

st.pyplot(fig2)

# Predict next closing price
latest_data = data[features].iloc[-1:]
next_prediction = model.predict(latest_data)

st.subheader("Next Closing Price Prediction")

st.success(
    f"Predicted next closing price: ${float(next_prediction[0]):.2f}"
)