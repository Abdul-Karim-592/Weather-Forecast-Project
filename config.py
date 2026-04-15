"""
Configuration file for the weather forecasting project
"""

# Location settings (CHANGE THIS TO YOUR CITY!)
LATITUDE = 51.5074  # London (example)
LONGITUDE = -0.1278
CITY_NAME = "London"

# Model Parameters
LOOKBACK_HOURS = 168  # Use past 7 days (168 hours) to make predictions
PREDICTION_HOURS = 48  # Predict next 48 hours

# Convert to steps (data is in 3-hour intervals)
LOOKBACK_STEPS = LOOKBACK_HOURS // 3  # 56 steps
PREDICTION_STEPS = PREDICTION_HOURS // 3  # 16 steps

# LSTM Model Architecture
LSTM_UNITS = 64
DROPOUT_RATE = 0.2
LEARNING_RATE = 0.001
BATCH_SIZE = 32
EPOCHS = 250
PATIENCE = 10

# Features used for training
FEATURES = ['temperature', 'precipitation', 'humidity', 'pressure', 'wind_speed', 'clouds']

# Success Criteria
TARGET_IMPROVEMENT = 25  # 25% improvement over persistence model

# Web Dashboard Settings
DASHBOARD_PORT = 5000
DASHBOARD_HOST = '127.0.0.1'