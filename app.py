"""
Flask Web Dashboard for Weather Forecasting
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from flask import Flask, render_template, jsonify, request
from datetime import datetime, timedelta
import joblib

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import config
from src.data_collection import WeatherDataCollector
from src.preprocessing import WeatherDataPreprocessor
from src.models import WeatherLSTMModel

app = Flask(__name__)

# Load trained model and preprocessor
MODEL_PATH = 'models/weather_lstm_model.h5'
PREPROCESSOR_PATH = 'models/preprocessor.pkl'

model = None
preprocessor = None

def load_model():
    """Load the trained LSTM model"""
    global model, preprocessor
    try:
        if os.path.exists(MODEL_PATH):
            model = WeatherLSTMModel()
            model.load_model(MODEL_PATH)
            print("✅ Model loaded successfully")
        else:
            print(f"⚠️ Model not found at {MODEL_PATH}. Please run train_model.py first")
        
        if os.path.exists(PREPROCESSOR_PATH):
            preprocessor = joblib.load(PREPROCESSOR_PATH)
            print("✅ Preprocessor loaded successfully")
        else:
            print(f"⚠️ Preprocessor not found at {PREPROCESSOR_PATH}")
    except Exception as e:
        print(f"Error loading model: {e}")

@app.route('/')
def dashboard():
    """Render the main dashboard"""
    return render_template('dashboard.html', 
                          city=config.CITY_NAME,
                          latitude=config.LATITUDE,
                          longitude=config.LONGITUDE)

@app.route('/api/current_weather')
def get_current_weather():
    """Get current weather data"""
    try:
        collector = WeatherDataCollector()
        forecast_df = collector.get_real_forecast_data()
        
        if forecast_df is not None and len(forecast_df) > 0:
            current = forecast_df.iloc[0]
            return jsonify({
                'temperature': float(current['temperature']),
                'precipitation': float(current['precipitation']),
                'humidity': float(current['humidity']),
                'pressure': float(current['pressure']),
                'wind_speed': float(current['wind_speed']),
                'clouds': float(current['clouds']),
                'timestamp': current['datetime'].strftime('%Y-%m-%d %H:%M')
            })
        return jsonify({'error': 'No forecast data available'})
    except Exception as e:
        print(f"Error in get_current_weather: {e}")
        return jsonify({'error': str(e)})

@app.route('/api/forecast')
def get_forecast():
    """Get 48-hour forecast from LSTM model"""
    try:
        if model is None or preprocessor is None:
            return jsonify({'error': 'Model not loaded. Please run train_model.py first'})
        
        collector = WeatherDataCollector()
        # Use forecast data directly for prediction
        forecast_df = collector.get_real_forecast_data()
        
        if forecast_df is None or len(forecast_df) < config.LOOKBACK_STEPS:
            # If not enough forecast data, use historical
            historical_df = collector.get_real_historical_data(days_back=30)
            if historical_df is None or len(historical_df) < config.LOOKBACK_STEPS:
                return jsonify({'error': f'Insufficient data. Need {config.LOOKBACK_STEPS} records'})
            data_df = historical_df
        else:
            data_df = forecast_df
        
        # Prepare features
        feature_columns = [
            'temperature', 'humidity', 'pressure', 'wind_speed', 'clouds',
            'hour_sin', 'hour_cos', 'month_sin', 'month_cos'
        ]
        
        # Get last lookback_steps
        recent_data = data_df.tail(config.LOOKBACK_STEPS).copy()
        
        # Add temporal features
        recent_data['datetime'] = pd.to_datetime(recent_data['datetime'])
        recent_data['hour'] = recent_data['datetime'].dt.hour
        recent_data['month'] = recent_data['datetime'].dt.month
        recent_data['hour_sin'] = np.sin(2 * np.pi * recent_data['hour'] / 24)
        recent_data['hour_cos'] = np.cos(2 * np.pi * recent_data['hour'] / 24)
        recent_data['month_sin'] = np.sin(2 * np.pi * recent_data['month'] / 12)
        recent_data['month_cos'] = np.cos(2 * np.pi * recent_data['month'] / 12)
        
        # Ensure all features exist
        for col in feature_columns:
            if col not in recent_data.columns:
                recent_data[col] = 0
        
        # Normalize
        feature_data = recent_data[feature_columns].values
        feature_scaled = preprocessor.scaler_X.transform(feature_data)
        
        # Reshape for LSTM
        X = feature_scaled.reshape(1, config.LOOKBACK_STEPS, len(feature_columns))
        
        # Predict
        temp_pred_scaled, precip_pred_scaled = model.predict(X)
        
        # Inverse transform
        temp_pred = preprocessor.inverse_transform_temperature(temp_pred_scaled[0])
        precip_pred = preprocessor.inverse_transform_precipitation(precip_pred_scaled[0])
        
        # Create timestamps
        start_time = datetime.now()
        timestamps = [(start_time + timedelta(hours=i*3)).strftime('%Y-%m-%d %H:%M') 
                      for i in range(config.PREDICTION_STEPS)]
        
        return jsonify({
            'timestamps': timestamps,
            'temperature': [float(x) for x in temp_pred],
            'precipitation': [float(x) for x in precip_pred]
        })
    except Exception as e:
        print(f"Error in get_forecast: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)})

@app.route('/api/model_performance')
def get_model_performance():
    """Get model performance metrics"""
    try:
        results_path = 'results/evaluation_results.csv'
        if os.path.exists(results_path):
            df = pd.read_csv(results_path)
            return jsonify(df.to_dict('records'))
        return jsonify({'error': 'No results found. Please run train_model.py first'})
    except Exception as e:
        print(f"Error in get_model_performance: {e}")
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    load_model()
    app.run(debug=True, host=config.DASHBOARD_HOST, port=config.DASHBOARD_PORT)