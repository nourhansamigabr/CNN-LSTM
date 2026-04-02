
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

file_path = "Tasla_Stock_Updated_V2.csv"   
date_column = "Date"          
feature_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
target_col = 'Close'

window_size = 60
train_ratio = 0.8


data = pd.read_csv(file_path)


if date_column in data.columns:
    data[date_column] = pd.to_datetime(data[date_column])
    data = data.sort_values(by=date_column)

data = data.dropna().reset_index(drop=True)

print("Data shape:", data.shape)
print(data.head())


features = data[feature_cols].values
target = data[[target_col]].values

split_index = int(len(data) * train_ratio)


scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()

scaler_X.fit(features[:split_index])
scaler_y.fit(target[:split_index])

features_scaled = scaler_X.transform(features)
target_scaled = scaler_y.transform(target).flatten()


X, y = [], []
indices = []

for i in range(window_size, len(data)):
    X.append(features_scaled[i-window_size:i])
    y.append(target_scaled[i])
    indices.append(i)

X = np.array(X)
y = np.array(y)
indices = np.array(indices)


train_mask = indices < split_index
test_mask = indices >= split_index

X_train, y_train = X[train_mask], y[train_mask]
X_test, y_test = X[test_mask], y[test_mask]

print("Train shape:", X_train.shape)
print("Test shape :", X_test.shape)

model = Sequential([
    Conv1D(64, 3, activation='relu', input_shape=(window_size, len(feature_cols))),
    MaxPooling1D(2),
    Dropout(0.2),

    Conv1D(64, 3, activation='relu'),
    MaxPooling1D(2),
    Dropout(0.2),

    LSTM(50),
    Dropout(0.2),

    Dense(25, activation='relu'),
    Dense(1)
])

model.compile(optimizer='adam', loss='mse')
model.summary()

early_stop = EarlyStopping(patience=10, restore_best_weights=True)
lr_reduce = ReduceLROnPlateau(patience=5)

history = model.fit(
    X_train, y_train,
    validation_split=0.1,
    epochs=50,
    batch_size=32,
    callbacks=[early_stop, lr_reduce],
    verbose=1
)

pred_scaled = model.predict(X_test)
pred = scaler_y.inverse_transform(pred_scaled)
y_test_inv = scaler_y.inverse_transform(y_test.reshape(-1, 1))

rmse = np.sqrt(mean_squared_error(y_test_inv, pred))
mae = mean_absolute_error(y_test_inv, pred)
mape = np.mean(np.abs((y_test_inv - pred) / y_test_inv)) * 100

print(f"RMSE: {rmse:.4f}")
print(f"MAE : {mae:.4f}")
print(f"MAPE: {mape:.2f}%")

plt.figure(figsize=(14,6))
plt.plot(y_test_inv, label='Actual')
plt.plot(pred, label='Predicted')
plt.legend()
plt.title("CNN-LSTM Stock Prediction")
plt.grid()
plt.show()

last_window = features_scaled[-window_size:]
last_window = np.expand_dims(last_window, axis=0)

next_scaled = model.predict(last_window)
next_value = scaler_y.inverse_transform(next_scaled)[0][0]

print(f"Next predicted value: {next_value:.2f}")