# GRU Model

This folder contains the configuration and model definition for the Gated Recurrent Unit (GRU) used for stock price prediction.

## Files:
- `model.py`: Defines the Keras GRU model structure
- `config.json`: Specifies the layers, hyperparameters, and optimizer for the model

## Model Architecture:
- Two GRU layers with 50 units each
- First GRU layer returns sequences, second returns single output
- Dropout layers for regularization
- Dense layers for final prediction

## Input:
- Timesteps: 49
- Features: 3 (Close, Volume, Scaled_sentiment)
