# LSTM Model

This folder contains the configuration and model definition for the Long Short-Term Memory (LSTM) network used for stock price prediction.

## Files:
- `model.py`: Defines the Keras LSTM model structure
- `config.json`: Specifies the layers, hyperparameters, and optimizer for the model

## Model Architecture:
- Three LSTM layers with 50 units each
- First two LSTM layers return sequences, third returns single output
- Dropout layers for regularization
- Dense layers for final prediction

## Input:
- Timesteps: 49
- Features: 3 (Close, Volume, Scaled_sentiment)
