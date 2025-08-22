from tensorflow.keras.layers import Input, LSTM, Dense
from tensorflow.keras.models import Model
from Attention import Attention
import json
from LSTM import train_test_split_series, get_data, normilizer_data
from LSTM import TRAIN_MODEL_FOLDER
    
def build_LSTM_ATT_model(train, test, units=50, batch_size=32, epochs=50, verbose=0):
    #Lớp đầu vào
    input = Input(shape=(train.shape[1], train.shape[2])) #shape=(timestep, feature)
    
    #Lớp LSTM trả về toàn bộ chuỗi 
    x = LSTM(units, activation='tanh', return_sequences=True)(input)
    
    #Lớp Attention
    context = Attention(units=32)(x)
    
    #Lớp kết quả
    y = Dense(1)(context)
    
    #Cấu trúc mô hình
    model = Model(inputs=input, outputs=y)
    
    #Cấu hình mô hình
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    
    #Train mô hình
    history = model.fit(train, test, batch_size, epochs, verbose, validation_split=0.2)
    
    return model, history
    
def training():
    data = get_data()
    
    #Chuẩn hoá data
    scaled_data, scale = normilizer_data(data)
    
    #Chia data vừa scale thành train và test
    X_train, X_test, y_train, y_test = train_test_split_series(scaled_data, window_size=30)
    
    #Huấn luyện mô hình
    model, history = build_LSTM_ATT_model(X_train, y_train, epochs=100)
    
    #Lưu mô hình
    model.save(TRAIN_MODEL_FOLDER + '/lstm_att.keras')
    
    #Lưu loss và mae
    with open (TRAIN_MODEL_FOLDER + '/lstm_att_history.json', 'w') as f:
        json.dump(history.history, f)
    
        
def main():
    training()

if __name__ == '__main__':
    main()