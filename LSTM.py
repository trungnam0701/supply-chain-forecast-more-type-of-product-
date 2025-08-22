from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.preprocessing import MinMaxScaler

import numpy as np
import pickle
import json

DATAFRAME_PATH = 'D:/Time_Series/suppy_chain_forcasting/supply_chain_forcasting(more products)/input/list_of_dataframe.pkl'
TRAIN_MODEL_FOLDER = 'D:/Time_Series/suppy_chain_forcasting/supply_chain_forcasting(more products)/model'

def get_data():
    try:
        with open(DATAFRAME_PATH, 'rb') as f:
            units_df_list = pickle.load(f)
            data = units_df_list[0]['qty']
            print('Đã lấy file data thành công')
            return data
    except Exception as e:
        return 'Lấy file thất bại'

def create_sequence(timeseries, window_size):
    X, y = [], []
    for i in range(len(timeseries) - window_size):
        X.append(timeseries[i:i+window_size])   # lấy đoạn cửa sổ
        y.append(timeseries[i+window_size])     # lấy nhãn (giá trị tiếp theo)
    return np.array(X), np.array(y)

def normilizer_data(data):
    scale = MinMaxScaler()
    #scaled data thành mảng 2 chiều vì đầu vào chuẩn LSTM
    scaled_data = scale.fit_transform(data.values.reshape(-1, 1))
    return scaled_data, scale

def train_test_split_series(data, window_size, test_size=0.2):
    X, y = create_sequence(data, window_size)
    
    if len(X) == 0:
        raise ValueError("Dữ liệu không đủ để tạo sequence. Hãy tăng dữ liệu hoặc giảm window_size.")
    
    split_index = int(len(X) * (1-test_size))
    #Phân chia X_train, X_test, y_train, y_test
    X_train, X_test = X[:split_index], X[split_index:]
    y_train, y_test = y[:split_index], y[split_index:]
    
    #Reshape lại X_train, X_Test do tiêu chuẩn đầu vào của LSTM
    X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
    X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))
    
    return X_train, X_test, y_train, y_test

def build_LSTM_model(X, y, units=50, epochs=50, batch_size=32, verbose=1):
    model = Sequential([
        LSTM(units, activation='tanh', input_shape=(X.shape[1], X.shape[2])), 
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    history = model.fit(X, y, epochs=epochs, batch_size=batch_size, verbose=verbose, validation_split=0.2)
    return model, history

def main():
    data = get_data()
    
    #Scale data
    scaled_data, scale = normilizer_data(data)
    
    #Tách dữ liệu vừa scale thành train và test
    X_train, X_test, y_train, y_test = train_test_split_series(scaled_data, window_size=30)
    
    #Huấn luyện mô hình
    model, history = build_LSTM_model(X_train, y_train, epochs=100)
    
    #Lưu mô hình training
    model.save(TRAIN_MODEL_FOLDER + '/lstm_model.keras')
    
    #Lưu loss và mae
    with open(TRAIN_MODEL_FOLDER + '/lstm_history.json', 'w') as f:
        json.dump(history.history, f)

#Thực thi hàm main
if __name__ == '__main__':
    main()