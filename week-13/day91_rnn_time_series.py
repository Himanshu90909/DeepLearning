"""
Day 91: RNN and Time Series Forecasting
Topic: Time series prediction with RNN
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error

np.random.seed(42)
n = 1000
t = np.linspace(0, 50, n)
ts = np.sin(t) + 0.5 * np.sin(2*t) + 0.1*t + np.random.randn(n) * 0.1

scaler = MinMaxScaler()
ts_scaled = scaler.fit_transform(ts.reshape(-1, 1)).flatten()

def create_seq(data, seq_len):
    X, y = [], []
    for i in range(len(data) - seq_len):
        X.append(data[i:i+seq_len]); y.append(data[i+seq_len])
    return np.array(X), np.array(y)

seq_len = 20
X, y = create_seq(ts_scaled, seq_len)
X = X.reshape(-1, seq_len, 1)
split = int(len(X) * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

rnn_model = models.Sequential([layers.SimpleRNN(32, input_shape=(seq_len, 1)), layers.Dense(16, activation='relu'), layers.Dense(1)])
rnn_model.compile(optimizer='adam', loss='mse')
rnn_model.fit(X_train, y_train, epochs=20, batch_size=32, verbose=0)
rnn_mse = mean_squared_error(y_test, rnn_model.predict(X_test, verbose=0))

lstm_model = models.Sequential([layers.LSTM(32, input_shape=(seq_len, 1)), layers.Dense(16, activation='relu'), layers.Dense(1)])
lstm_model.compile(optimizer='adam', loss='mse')
lstm_model.fit(X_train, y_train, epochs=20, batch_size=32, verbose=0)
lstm_mse = mean_squared_error(y_test, lstm_model.predict(X_test, verbose=0))

print(f"SimpleRNN MSE: {rnn_mse:.6f}")
print(f"LSTM MSE:      {lstm_mse:.6f}")

# Multi-step forecast
last_seq = X_test[-1:]
predictions = []
current = last_seq.copy()
for _ in range(10):
    pred = lstm_model.predict(current, verbose=0)[0, 0]
    predictions.append(pred)
    current = np.roll(current, -1, axis=1)
    current[0, -1, 0] = pred
print(f"10-step forecast: {scaler.inverse_transform(np.array(predictions).reshape(-1, 1)).flatten().round(3)}")

print("\nKey: LSTM outperforms SimpleRNN on long sequences (no vanishing gradient)")
print("Multi-step: feed predictions back as input (autoregressive)")
