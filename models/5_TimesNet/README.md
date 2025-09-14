# TimesNet Model

This folder contains the configuration and model definition for the TimesNet architecture used for stock price prediction.

## Files:
- `model.py`: Defines the TimesNet model structure with multi-scale temporal convolutions
- `config.json`: Specifies the layers, hyperparameters, and optimizer for the model

## Model Architecture:
- Multi-scale temporal convolution blocks with different kernel sizes
- Layer normalization for stable training
- Global average pooling for feature aggregation
- Dense layers for final prediction

## Key Features:
- Multi-scale feature extraction with kernels of size 3, 5, and 7
- Captures both short-term and long-term temporal patterns
- Efficient architecture for time series forecasting

## Input:
- Timesteps: 49
- Features: 3 (Close, Volume, Scaled_sentiment)
