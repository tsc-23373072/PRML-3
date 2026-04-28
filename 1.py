import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns 
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score 
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM

def series_to_supervised(data, n_in=1, n_out=1, dropnan=True):
    n_vars = 1 if type(data) is list else data.shape[1]
    df = pd.DataFrame(data)
    cols, names = list(), list()
    for i in range(n_in, 0, -1):
        cols.append(df.shift(i))
        names += [('var%d(t-%d)' % (j+1, i)) for j in range(n_vars)]
    for i in range(0, n_out):
        cols.append(df.shift(-i))
        if i == 0:
            names += [('var%d(t)' % (j+1)) for j in range(n_vars)]
        else:
            names += [('var%d(t+%d)' % (j+1, i)) for j in range(n_vars)]
    agg = pd.concat(cols, axis=1)
    agg.columns = names
    if dropnan:
        agg.dropna(inplace=True)
    return agg

print("开始加载并预处理数据...")
dataset = pd.read_csv('LSTM-Multivariate_pollution.csv', header=0, index_col=0)
dataset['pollution'] = dataset['pollution'].fillna(0)
values = dataset.values

encoder = LabelEncoder()
values[:, 4] = encoder.fit_transform(values[:, 4])
values = values.astype('float32')

plt.figure(figsize=(10, 8))
df_for_corr = pd.DataFrame(values, columns=dataset.columns)
corr_matrix = df_for_corr.corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=.5)
plt.title('Feature Correlation Heatmap')
plt.show()

scaler = MinMaxScaler(feature_range=(0, 1))
scaled = scaler.fit_transform(values)
reframed = series_to_supervised(scaled, 1, 1)
reframed.drop(reframed.columns[[9,10,11,12,13,14,15]], axis=1, inplace=True)

values = reframed.values
n_train_hours = 365 * 24 * 4
train = values[:n_train_hours, :]
test = values[n_train_hours:, :]

train_X, train_y = train[:, :-1], train[:, -1]
test_X, test_y = test[:, :-1], test[:, -1]

train_X = train_X.reshape((train_X.shape[0], 1, train_X.shape[1]))
test_X = test_X.reshape((test_X.shape[0], 1, test_X.shape[1]))

model = Sequential()
model.add(LSTM(50, input_shape=(train_X.shape[1], train_X.shape[2])))
model.add(Dense(1))
model.compile(loss='mae', optimizer='adam')

print("\n开始训练模型...")
history = model.fit(train_X, train_y, epochs=50, batch_size=72, validation_data=(test_X, test_y), verbose=2, shuffle=False)

plt.figure(figsize=(10, 6))
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Test Loss')
plt.title('Model Loss Over Epochs')
plt.xlabel('Epochs')
plt.ylabel('Loss (MAE)')
plt.legend()
plt.show()


yhat = model.predict(test_X)
test_X_reshaped = test_X.reshape((test_X.shape[0], test_X.shape[2]))

inv_yhat = np.concatenate((yhat, test_X_reshaped[:, 1:]), axis=1)
inv_yhat = scaler.inverse_transform(inv_yhat)
inv_yhat = inv_yhat[:, 0] 

test_y_reshaped = test_y.reshape((len(test_y), 1))
inv_y = np.concatenate((test_y_reshaped, test_X_reshaped[:, 1:]), axis=1)
inv_y = scaler.inverse_transform(inv_y)
inv_y = inv_y[:, 0] 


rmse = np.sqrt(mean_squared_error(inv_y, inv_yhat))
mae = mean_absolute_error(inv_y, inv_yhat)
r2 = r2_score(inv_y, inv_yhat)

print(f'\n--- 模型在测试集上的最终表现 ---')
print(f'均方根误差 (RMSE): {rmse:.3f}')
print(f'平均绝对误差 (MAE): {mae:.3f}')
print(f'决定系数 (R^2): {r2:.3f}')
print(f'--------------------------------')

plt.figure(figsize=(15, 6))
plt.plot(inv_y[:200], label='Actual PM2.5', color='blue', alpha=0.6)
plt.plot(inv_yhat[:200], label='Predicted PM2.5', color='red', alpha=0.8)
plt.title('PM2.5 Forecasting (First 200 hours of Test Set)')
plt.xlabel('Hours')
plt.ylabel('PM2.5 Concentration')
plt.legend()
plt.show()


plt.figure(figsize=(8, 8))
plt.scatter(inv_y, inv_yhat, alpha=0.3, color='teal')

plt.plot([inv_y.min(), inv_y.max()], [inv_y.min(), inv_y.max()], 'r--', lw=2, label='Ideal Fit (y=x)')
plt.title('Actual vs Predicted PM2.5 (Global Scatter Plot)')
plt.xlabel('Actual PM2.5 Concentration')
plt.ylabel('Predicted PM2.5 Concentration')
plt.legend()
plt.show()

residuals = inv_y - inv_yhat
plt.figure(figsize=(10, 6))
sns.histplot(residuals, bins=50, kde=True, color='purple')
plt.title('Residuals Distribution (Actual - Predicted)')
plt.xlabel('Error Value')
plt.ylabel('Frequency')
plt.show()