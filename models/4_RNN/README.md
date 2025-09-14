# RNN Model

This folder contains the configuration and model definition for the Recurrent Neural Network (RNN) used for stock price prediction.

## Files:
- `model.py`: Defines the Keras RNN model structure using SimpleRNN layers
- `config.json`: Specifies the layers, hyperparameters, and optimizer for the model

## Model Architecture:
- Two SimpleRNN layers with 50 units each
- First RNN layer returns sequences, second returns single output
- Dropout layers for regularization
- Dense layers for final prediction

## Input:
- Timesteps: 49
- Features: 3 (Close, Volume, Scaled_sentiment)
