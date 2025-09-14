# Transformer Model

This folder contains the configuration and model definition for the Transformer architecture used for stock price prediction.

## Files:
- `model.py`: Defines the Transformer model structure with self-attention mechanisms
- `config.json`: Specifies the layers, hyperparameters, and optimizer for the model

## Model Architecture:
- Multi-head self-attention layers for capturing long-range dependencies
- Positional encoding to provide sequence order information
- Feed-forward networks with residual connections
- Layer normalization for stable training
- Global average pooling for sequence aggregation

## Key Features:
- Self-attention mechanism for capturing temporal relationships
- Parallel processing of sequence elements
- Positional encoding for sequence order awareness
- Residual connections and layer normalization

## Input:
- Timesteps: 49
- Features: 3 (Close, Volume, Scaled_sentiment)
