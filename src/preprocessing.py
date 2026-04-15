"""
Data preprocessing and feature engineering for weather forecasting
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class WeatherDataPreprocessor:
    """Preprocess weather data for LSTM model"""
    
    def __init__(self, lookback_steps=None, prediction_steps=None):
        self.lookback_steps = lookback_steps or config.LOOKBACK_STEPS
        self.prediction_steps = prediction_steps or config.PREDICTION_STEPS
        self.scaler_X = MinMaxScaler()
        self.scaler_y_temp = MinMaxScaler()
        self.scaler_y_precip = MinMaxScaler()
        
    def clean_data(self, df):
        """Handle missing values and outliers"""
        df = df.copy()
        
        # Handle missing values
        if df.isnull().sum().sum() > 0:
            print(f"  Found {df.isnull().sum().sum()} missing values - filling...")
            df = df.fillna(method='ffill').fillna(method='bfill')
        
        # Handle outliers
        if 'temperature' in df.columns:
            df.loc[df['temperature'] < -30, 'temperature'] = -30
            df.loc[df['temperature'] > 50, 'temperature'] = 50
        
        if 'precipitation' in df.columns:
            df.loc[df['precipitation'] < 0, 'precipitation'] = 0
        
        if 'humidity' in df.columns:
            df.loc[df['humidity'] < 0, 'humidity'] = 0
            df.loc[df['humidity'] > 100, 'humidity'] = 100
        
        return df
    
    def add_temporal_features(self, df):
        """Add time-based features for better pattern recognition"""
        df = df.copy()
        
        if 'datetime' in df.columns:
            df['hour'] = df['datetime'].dt.hour
            df['day_of_week'] = df['datetime'].dt.dayofweek
            df['month'] = df['datetime'].dt.month
            
            # Cyclical encoding
            df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
            df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
            df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
            df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
            df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
            df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        
        return df
    
    def create_sequences(self, X_data, y_temp_data, y_precip_data):
        """
        Create sequences for LSTM multi-step forecasting
        
        Args:
            X_data: normalized feature array (all features including temperature for input)
            y_temp_data: temperature target values
            y_precip_data: precipitation target values
        """
        X, y_temp, y_precip = [], [], []
        
        total_sequences = len(X_data) - self.lookback_steps - self.prediction_steps
        
        for i in range(total_sequences):
            # Input sequence: lookback_steps of features
            X.append(X_data[i:i + self.lookback_steps, :])
            
            # Target sequences: next prediction_steps of temperature and precipitation
            temp_targets = y_temp_data[i + self.lookback_steps:i + self.lookback_steps + self.prediction_steps]
            precip_targets = y_precip_data[i + self.lookback_steps:i + self.lookback_steps + self.prediction_steps]
            
            y_temp.append(temp_targets)
            y_precip.append(precip_targets)
        
        return np.array(X), np.array(y_temp), np.array(y_precip)
    
    def prepare_data(self, df, feature_columns, target_columns):
        """Complete data preparation pipeline"""
        print("\n" + "="*50)
        print("🔧 DATA PREPROCESSING")
        print("="*50)
        
        print("[1/4] Cleaning data...")
        df = self.clean_data(df)
        
        print("[2/4] Adding temporal features...")
        df = self.add_temporal_features(df)
        
        print("[3/4] Selecting features...")
        
        # Features for input (excluding the targets we want to predict)
        # We keep temperature as a feature because past temperature helps predict future temperature
        available_features = []
        for col in feature_columns:
            if col in df.columns:
                available_features.append(col)
            else:
                print(f"     Warning: {col} not found in data - skipping")
        
        print(f"     Input features ({len(available_features)}): {available_features}")
        
        # Target columns (what we want to predict)
        available_targets = []
        for col in target_columns:
            if col in df.columns:
                available_targets.append(col)
            else:
                print(f"     Warning: {col} not found in data")
        
        print(f"     Target variables: {available_targets}")
        
        # Check if we have the required data
        if len(available_features) == 0:
            raise ValueError("No features found in data!")
        if 'temperature' not in available_targets:
            raise ValueError("Temperature column not found in data!")
        if 'precipitation' not in available_targets:
            raise ValueError("Precipitation column not found in data!")
        
        print("[4/4] Normalizing and creating sequences...")
        
        # Extract feature data for input
        feature_data = df[available_features].values
        
        # Extract target data separately
        temp_data = df['temperature'].values
        precip_data = df['precipitation'].values
        
        # Normalize features
        feature_scaled = self.scaler_X.fit_transform(feature_data)
        
        # Fit target scalers
        self.scaler_y_temp.fit(temp_data.reshape(-1, 1))
        self.scaler_y_precip.fit(precip_data.reshape(-1, 1))
        
        # Normalize targets
        temp_scaled = self.scaler_y_temp.transform(temp_data.reshape(-1, 1)).flatten()
        precip_scaled = self.scaler_y_precip.transform(precip_data.reshape(-1, 1)).flatten()
        
        # Create sequences
        X, y_temp_scaled, y_precip_scaled = self.create_sequences(
            feature_scaled, temp_scaled, precip_scaled
        )
        
        print(f"\n✅ Preprocessing complete!")
        print(f"   Sequences created: {X.shape[0]}")
        print(f"   Input shape: {X.shape}")
        print(f"   Temperature targets shape: {y_temp_scaled.shape}")
        print(f"   Precipitation targets shape: {y_precip_scaled.shape}")
        
        return X, y_temp_scaled, y_precip_scaled, available_features
    
    def split_data(self, X, y_temp, y_precip, test_size=0.2, val_size=0.2):
        """Split data into train, validation, and test sets"""
        n = len(X)
        test_split = int(n * (1 - test_size))
        val_split = int(test_split * (1 - val_size))
        
        X_train = X[:val_split]
        y_temp_train = y_temp[:val_split]
        y_precip_train = y_precip[:val_split]
        
        X_val = X[val_split:test_split]
        y_temp_val = y_temp[val_split:test_split]
        y_precip_val = y_precip[val_split:test_split]
        
        X_test = X[test_split:]
        y_temp_test = y_temp[test_split:]
        y_precip_test = y_precip[test_split:]
        
        print(f"\n📊 DATA SPLIT:")
        print(f"   Training: {X_train.shape[0]} ({X_train.shape[0]/n*100:.0f}%)")
        print(f"   Validation: {X_val.shape[0]} ({X_val.shape[0]/n*100:.0f}%)")
        print(f"   Test: {X_test.shape[0]} ({X_test.shape[0]/n*100:.0f}%)")
        
        return (X_train, X_val, X_test, 
                y_temp_train, y_temp_val, y_temp_test,
                y_precip_train, y_precip_val, y_precip_test)
    
    def inverse_transform_temperature(self, scaled_data):
        """Convert scaled temperature back to original values"""
        scaled_data = np.array(scaled_data).reshape(-1, 1)
        return self.scaler_y_temp.inverse_transform(scaled_data).flatten()
    
    def inverse_transform_precipitation(self, scaled_data):
        """Convert scaled precipitation back to original values"""
        scaled_data = np.array(scaled_data).reshape(-1, 1)
        return self.scaler_y_precip.inverse_transform(scaled_data).flatten()