import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler


class RandomForestModel():
    """A class for building a Random Forest model for time series prediction"""

    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()

    def build_model(self, configs):
        """Build Random Forest model based on configuration"""
        
        self.model = RandomForestRegressor(
            n_estimators=configs['model']['n_estimators'],
            max_depth=configs['model']['max_depth'],
            min_samples_split=configs['model']['min_samples_split'],
            min_samples_leaf=configs['model']['min_samples_leaf'],
            random_state=configs['model']['random_state'],
            n_jobs=-1
        )
        
        print('[Model] Random Forest Model Initialized Successfully')

    def prepare_data(self, data, sequence_length=49):
        """Prepare time series data for Random Forest by creating features from time windows"""
        
        # Convert time series to supervised learning format
        X, y = [], []
        
        for i in range(sequence_length, len(data)):
            # Use previous sequence_length time steps as features
            X.append(data[i-sequence_length:i].flatten())
            y.append(data[i, 0])  # Predict Close price (first column)
        
        return np.array(X), np.array(y)

    def train(self, X, y):
        """Train the Random Forest model"""
        
        # Normalize features
        X_scaled = self.scaler.fit_transform(X)
        
        # Train the model
        self.model.fit(X_scaled, y)
        
        print('[Model] Random Forest Training Completed')

    def predict(self, X):
        """Make predictions using the trained model"""
        
        # Normalize features using the same scaler
        X_scaled = self.scaler.transform(X)
        
        # Make predictions
        predictions = self.model.predict(X_scaled)
        
        return predictions

    def feature_importance(self):
        """Get feature importance scores"""
        
        if self.model is not None:
            return self.model.feature_importances_
        else:
            return None
