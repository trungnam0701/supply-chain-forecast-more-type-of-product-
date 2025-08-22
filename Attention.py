import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Layer
import pickle

PATH = 'D:/Time_Series/suppy_chain_forcasting/supply_chain_forcasting(more products)/input/list_of_dataframe.pkl'

class Attention(Layer):
    def __init__(self, units=32, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        
    def build(self, input_shape):
        feature = int(input_shape[-1])
        
        #Khởi tạo trọng số bằng thuật toán Glorot Uniform -> Cân bằng input - output
        self.Wx = self.add_weight(
            shape=(feature, self.units),
            initializer="glorot_uniform",
            name="Wx"
        )
        
        #Khởi tạo bias = 0
        self.b = self.add_weight(
            shape=(self.units,),
            initializer="zeros",
            name="b"
        )
        
        #Khởi tạo output
        self.v = self.add_weight(
            shape=(self.units, 1),
            initializer="glorot_uniform",
            name="v"
        )
        super().build(input_shape)

    def call(self, inputs, training=None):
        # 1) Chiếu vào không gian ẩn: xW + b
        linear = tf.tensordot(inputs, self.Wx, axes=[[2], [0]])
        hidden_space = tf.tanh(linear + self.b)

        # 2) Điểm số attention
        score = tf.tensordot(hidden_space, self.v, axes=[[2], [0]])

        # 3) Trọng số attention
        attn_weights = tf.nn.softmax(score, axis=1)

        # 4) Vector ngữ cảnh
        context = tf.reduce_sum(attn_weights * inputs, axis=1)
        print("[5] context.shape:", context.shape)
        return context
    
    #Lưu tham số -> để lưu mô hình huấn luyện
    def get_config(self):
        cfg = super.get_config()
        cfg.update({'units':self.units})
        return cfg
    
def get_data():
    try:
        with open(PATH, 'rb') as f:
            units_df_list = pickle.load(f)
        return units_df_list
    except Exception as e:
        return 'Mở file thất bại'
    
def main():
    #Lấy data
    data = get_data()
    
    #Data đầu tiên
    first_data = data[0]['qty']
    
    #5 ngày đầu tiên
    data_5_day_first = first_data[:5]
    
    #Đổi giá trị sang mảng 2 chiều
    qty_values_reshape = data_5_day_first.values.reshape(-1, 1)
    print(qty_values_reshape)
    
    #Thêm chiều batch -> (1, timesteps, features)
    qty_values_reshape = np.expand_dims(qty_values_reshape, axis=0)
    print(f'Input Shape: {qty_values_reshape.shape}')
    
    
    att = Attention(units=32)
    context = att(qty_values_reshape)
    print(f'Context: {context.numpy()}')
        
#Thực thi file main
if __name__ == '__main__':
    main()



