import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Layer
from tensorflow.keras.saving import register_keras_serializable
import pickle

@register_keras_serializable()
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
        return context
    
    #Lưu tham số -> để lưu mô hình huấn luyện
    def get_config(self):
        cfg = super().get_config()
        cfg.update({'units':self.units})
        return cfg



