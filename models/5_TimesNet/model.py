import numpy as np
import tensorflow as tf
from keras.layers import Dense, Dropout, Conv1D, LayerNormalization, MultiHeadAttention
from keras.models import Sequential, Model
from keras import layers


class TimesNetModel():
    """A class for building a TimesNet model for time series prediction"""

    def __init__(self):
        self.model = None

    def build_model(self, configs):
        """Build TimesNet model based on configuration"""
        
        input_shape = (configs['model']['input_timesteps'], configs['model']['input_dim'])
        inputs = layers.Input(shape=input_shape)
        
        x = inputs
        
        # TimesNet-inspired architecture with temporal convolutions
        for layer_config in configs['model']['layers']:
            if layer_config['type'] == 'timesnet_block':
                # Multi-scale temporal convolution
                conv_outputs = []
                for kernel_size in layer_config['kernel_sizes']:
                    conv = layers.Conv1D(filters=layer_config['filters'], 
                                       kernel_size=kernel_size, 
                                       padding='same', 
                                       activation='relu')(x)
                    conv_outputs.append(conv)
                
                # Concatenate multi-scale features
                x = layers.Concatenate()(conv_outputs)
                x = layers.LayerNormalization()(x)
                
            elif layer_config['type'] == 'dropout':
                x = layers.Dropout(layer_config['rate'])(x)
                
            elif layer_config['type'] == 'global_pool':
                x = layers.GlobalAveragePooling1D()(x)
                
            elif layer_config['type'] == 'dense':
                x = layers.Dense(layer_config['neurons'], 
                               activation=layer_config['activation'])(x)
        
        self.model = Model(inputs=inputs, outputs=x)
        self.model.compile(loss=configs['model']['loss'], 
                          optimizer=configs['model']['optimizer'])
        print('[Model] TimesNet Model Compiled Successfully')
