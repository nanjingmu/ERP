import numpy as np
from keras.layers import Dense, Dropout, SimpleRNN
from keras.models import Sequential


class Model():
    """A class for building a RNN model for time series prediction"""

    def __init__(self):
        self.model = Sequential()

    def build_model(self, configs):
        """Build RNN model based on configuration"""
        
        for layer in configs['model']['layers']:
            neurons = layer['neurons'] if 'neurons' in layer else None
            dropout_rate = layer['rate'] if 'rate' in layer else None
            activation = layer['activation'] if 'activation' in layer else None
            return_seq = layer['return_seq'] if 'return_seq' in layer else None
            input_timesteps = layer['input_timesteps'] if 'input_timesteps' in layer else None
            input_dim = layer['input_dim'] if 'input_dim' in layer else None

            if layer['type'] == 'simplernn':
                if 'input_timesteps' in layer and 'input_dim' in layer:
                    self.model.add(SimpleRNN(neurons, 
                                            return_sequences=return_seq,
                                            input_shape=(input_timesteps, input_dim)))
                else:
                    self.model.add(SimpleRNN(neurons, return_sequences=return_seq))

            elif layer['type'] == 'dropout':
                self.model.add(Dropout(dropout_rate))

            elif layer['type'] == 'dense':
                self.model.add(Dense(neurons, activation=activation))

        self.model.compile(loss=configs['model']['loss'], optimizer=configs['model']['optimizer'])
        print('[Model] RNN Model Compiled Successfully')
