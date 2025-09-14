# Random Forest Model

This folder contains the configuration and model definition for the Random Forest algorithm used for stock price prediction.

## Files:
- `model.py`: Defines the Random Forest model structure using scikit-learn
- `config.json`: Specifies the hyperparameters and data configuration for the model

## Model Architecture:
- Ensemble of 100 decision trees
- Maximum depth of 10 levels per tree
- Minimum 5 samples required to split an internal node
- Minimum 2 samples required to be at a leaf node
- Feature normalization using StandardScaler

## Key Features:
- Non-parametric ensemble method
- Handles non-linear relationships well
- Provides feature importance rankings
- Robust to overfitting through ensemble averaging
- No assumptions about data distribution

## Data Preprocessing:
- Converts time series to supervised learning format
- Uses sliding window approach with 49 timesteps as features
- Each sample contains 147 features (49 timesteps × 3 features)
- Standardizes features for better performance

## Input:
- Timesteps: 49
- Features: 3 (Close, Volume, Scaled_sentiment)
- Total Features per Sample: 147 (flattened time window)
