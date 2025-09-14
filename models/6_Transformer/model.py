import numpy as np
import tensorflow as tf
from keras.layers import Dense, Dropout, LayerNormalization, MultiHeadAttention
from keras.models import Model
from keras import layers


class TransformerModel():
    """A class for building a Transformer model for time series prediction"""

    def __init__(self):
        self.model = None

    def build_model(self, configs):
        """Build Transformer model based on configuration"""
        
        input_shape = (configs['model']['input_timesteps'], configs['model']['input_dim'])
        inputs = layers.Input(shape=input_shape)
        
        x = inputs
        
        # Add positional encoding
        x = self.add_positional_encoding(x, configs['model']['input_timesteps'])
        
        # Transformer blocks
        for layer_config in configs['model']['layers']:
            if layer_config['type'] == 'transformer_block':
                x = self.transformer_block(x, 
                                         layer_config['num_heads'], 
                                         layer_config['ff_dim'],
                                         layer_config['dropout_rate'])
                
            elif layer_config['type'] == 'global_pool':
                x = layers.GlobalAveragePooling1D()(x)
                
            elif layer_config['type'] == 'dense':
                x = layers.Dense(layer_config['neurons'], 
                               activation=layer_config['activation'])(x)
                
            elif layer_config['type'] == 'dropout':
                x = layers.Dropout(layer_config['rate'])(x)
        
        self.model = Model(inputs=inputs, outputs=x)
        self.model.compile(loss=configs['model']['loss'], 
                          optimizer=configs['model']['optimizer'])
        print('[Model] Transformer Model Compiled Successfully')

    def add_positional_encoding(self, x, max_len):
        """Add positional encoding to input embeddings"""
        seq_len = tf.shape(x)[1]
        d_model = tf.shape(x)[2]
        
        # Create positional encoding
        pos = tf.range(seq_len, dtype=tf.float32)[:, tf.newaxis]
        i = tf.range(d_model, dtype=tf.float32)[tf.newaxis, :]
        
        angle_rates = 1 / tf.pow(10000.0, (2 * (i // 2)) / tf.cast(d_model, tf.float32))
        angle_rads = pos * angle_rates
        
        sines = tf.sin(angle_rads[:, 0::2])
        cosines = tf.cos(angle_rads[:, 1::2])
        
        pos_encoding = tf.concat([sines, cosines], axis=-1)
        pos_encoding = pos_encoding[tf.newaxis, ...]
        
        return x + pos_encoding

    def transformer_block(self, x, num_heads, ff_dim, dropout_rate):
        """Create a transformer block"""
        # Multi-head self-attention
        attn_output = layers.MultiHeadAttention(num_heads=num_heads, 
                                              key_dim=x.shape[-1])(x, x)
        attn_output = layers.Dropout(dropout_rate)(attn_output)
        out1 = layers.LayerNormalization(epsilon=1e-6)(x + attn_output)
        
        # Feed forward network
        ffn_output = layers.Dense(ff_dim, activation='relu')(out1)
        ffn_output = layers.Dense(x.shape[-1])(ffn_output)
        ffn_output = layers.Dropout(dropout_rate)(ffn_output)
        
        return layers.LayerNormalization(epsilon=1e-6)(out1 + ffn_output)
