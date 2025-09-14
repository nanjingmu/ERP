import numpy as np
from keras.layers import Dense, Dropout, Conv1D, MaxPooling1D, Flatten
from keras.models import Sequential


class Model():
    """A class for building a CNN model for time series prediction"""

    def __init__(self):
        self.model = Sequential()

    def build_model(self, configs):
        """Build CNN model based on configuration"""
        
        for layer in configs['model']['layers']:
            neurons = layer['neurons'] if 'neurons' in layer else None
            dropout_rate = layer['rate'] if 'rate' in layer else None
            activation = layer['activation'] if 'activation' in layer else None
            input_timesteps = layer['input_timesteps'] if 'input_timesteps' in layer else None
            input_dim = layer['input_dim'] if 'input_dim' in layer else None

            if layer['type'] == 'cnn':
                if 'input_timesteps' in layer and 'input_dim' in layer:
                    self.model.add(Conv1D(filters=layer['neurons'],
                                          kernel_size=layer['kernel_size'],
                                          activation='relu',
                                          input_shape=(layer['input_timesteps'], layer['input_dim'])))
                else:
                    self.model.add(Conv1D(filters=layer['neurons'],
                                          kernel_size=layer['kernel_size'],
                                          activation='relu'))
                self.model.add(MaxPooling1D(pool_size=2))

            elif layer['type'] == 'dropout':
                self.model.add(Dropout(layer['rate']))

            elif layer['type'] == 'dense':
                # Add Flatten layer before first dense layer
                if 'flattened' not in locals():
                    self.model.add(Flatten())
                    flattened = True
                self.model.add(Dense(layer['neurons'], activation=layer['activation']))

        self.model.compile(loss=configs['model']['loss'], optimizer=configs['model']['optimizer'])
        print('[Model] CNN Model Compiled Successfully')
