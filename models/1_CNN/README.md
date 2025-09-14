# CNN Model

This folder contains the configuration and model definition for the 1D Convolutional Neural Network (CNN) used for stock price prediction.

## Files:
- `model.py`: Defines the Keras CNN model structure with Conv1D layers
- `config.json`: Specifies the layers, hyperparameters, and optimizer for the model

## Model Architecture:
- Two Conv1D layers with 50 filters each
- MaxPooling1D layers for dimensionality reduction
- Dropout layers for regularization
- Dense layers for final prediction

## Input:
- Timesteps: 49
- Features: 3 (Close, Volume, Scaled_sentiment)
