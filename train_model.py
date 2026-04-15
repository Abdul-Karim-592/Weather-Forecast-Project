"""
Train the LSTM model with REAL weather data
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import config
from src.data_collection import WeatherDataCollector
from src.preprocessing import WeatherDataPreprocessor
from src.models import WeatherLSTMModel, PersistenceModel
from src.evaluate import WeatherEvaluator
from src.utils import ensure_directory_exists, plot_training_history, set_plot_style


def train_model():
    """Train the LSTM model with REAL data"""
    
    print("\n" + "="*60)
    print("🌤️  WEATHER FORECASTING LSTM MODEL TRAINING")
    print("="*60)
    print(f"📍 Location: {config.CITY_NAME} ({config.LATITUDE}, {config.LONGITUDE})")
    print(f"📊 Predict: {config.PREDICTION_HOURS} hours ahead")
    print(f"🎯 Target improvement: {config.TARGET_IMPROVEMENT}%")
    print("="*60)
    
    # Create directories
    for dir_name in ['data', 'models', 'results']:
        ensure_directory_exists(dir_name)
    
    set_plot_style()
    
    # STEP 1: Collect REAL data
    print("\n📥 STEP 1: Collecting REAL Weather Data")
    print("-"*40)
    collector = WeatherDataCollector()
    historical_df, forecast_df = collector.collect_data()
    
    # STEP 2: Preprocess
    print("\n🔧 STEP 2: Preprocessing Data")
    print("-"*40)
    preprocessor = WeatherDataPreprocessor()
    
    feature_columns = [
        'temperature', 'humidity', 'pressure', 'wind_speed', 'clouds',
        'hour_sin', 'hour_cos', 'month_sin', 'month_cos'
    ]
    target_columns = ['temperature', 'precipitation']
    
    X, y_temp, y_precip, used_features = preprocessor.prepare_data(
        historical_df, feature_columns, target_columns
    )
    
    # Split data
    (X_train, X_val, X_test,
     y_temp_train, y_temp_val, y_temp_test,
     y_precip_train, y_precip_val, y_precip_test) = preprocessor.split_data(
        X, y_temp, y_precip, test_size=0.2, val_size=0.2
    )
    
    # STEP 3: Train LSTM
    print("\n🧠 STEP 3: Training LSTM Model")
    print("-"*40)
    lstm_model = WeatherLSTMModel(
        lookback_steps=config.LOOKBACK_STEPS,
        prediction_steps=config.PREDICTION_STEPS,
        n_features=X_train.shape[2],
        lstm_units=config.LSTM_UNITS
    )
    
    lstm_model.build_model()
    history = lstm_model.train(
        X_train, y_temp_train, y_precip_train,
        X_val, y_temp_val, y_precip_val,
        epochs=config.EPOCHS,
        batch_size=config.BATCH_SIZE
    )
    
    plot_training_history(history, save_path='results/training_history.png')
    lstm_model.save_model('models/weather_lstm_model.h5')
    
    # Save preprocessor
    joblib.dump(preprocessor, 'models/preprocessor.pkl')
    
    # STEP 4: Evaluate
    print("\n📊 STEP 4: Evaluating Model")
    print("-"*40)
    
    # Get predictions
    y_temp_pred_scaled, y_precip_pred_scaled = lstm_model.predict(X_test)
    
    # Inverse transform to original scale
    y_temp_test_orig = preprocessor.inverse_transform_temperature(y_temp_test)
    y_temp_pred_orig = preprocessor.inverse_transform_temperature(y_temp_pred_scaled)
    y_precip_test_orig = preprocessor.inverse_transform_precipitation(y_precip_test)
    y_precip_pred_orig = preprocessor.inverse_transform_precipitation(y_precip_pred_scaled)
    
    # Print shapes for debugging
    print(f"\nShape check:")
    print(f"  y_temp_test_orig shape: {y_temp_test_orig.shape}")
    print(f"  y_temp_pred_orig shape: {y_temp_pred_orig.shape}")
    print(f"  y_precip_test_orig shape: {y_precip_test_orig.shape}")
    print(f"  y_precip_pred_orig shape: {y_precip_pred_orig.shape}")
    
    # Reshape if needed (if they are 1D, they should be 2D)
    if y_temp_test_orig.ndim == 1:
        # Reshape to (n_samples, prediction_steps)
        y_temp_test_orig = y_temp_test_orig.reshape(-1, config.PREDICTION_STEPS)
        y_temp_pred_orig = y_temp_pred_orig.reshape(-1, config.PREDICTION_STEPS)
        y_precip_test_orig = y_precip_test_orig.reshape(-1, config.PREDICTION_STEPS)
        y_precip_pred_orig = y_precip_pred_orig.reshape(-1, config.PREDICTION_STEPS)
        print(f"\n  Reshaped to: {y_temp_test_orig.shape}")
    
    # Persistence baseline
    persistence_model = PersistenceModel(prediction_steps=config.PREDICTION_STEPS)
    
    persistence_temp_preds = []
    persistence_precip_preds = []
    
    # For persistence, use the first value of each target sequence as the "last observed"
    for i in range(len(y_temp_test_orig)):
        # Get the first temperature in the sequence (the "last observed" before prediction)
        last_temp = y_temp_test_orig[i][0]
        last_precip = y_precip_test_orig[i][0]
        
        temp_pred, precip_pred = persistence_model.predict(last_temp, last_precip)
        persistence_temp_preds.append(temp_pred)
        persistence_precip_preds.append(precip_pred)
    
    persistence_temp_preds = np.array(persistence_temp_preds)
    persistence_precip_preds = np.array(persistence_precip_preds)
    
    # Evaluate
    evaluator = WeatherEvaluator()
    lstm_results = evaluator.evaluate_model(
        y_temp_test_orig, y_temp_pred_orig,
        y_precip_test_orig, y_precip_pred_orig
    )
    persistence_results = evaluator.evaluate_model(
        y_temp_test_orig, persistence_temp_preds,
        y_precip_test_orig, persistence_precip_preds
    )
    
    evaluator.print_results(lstm_results, "LSTM Model")
    evaluator.print_results(persistence_results, "Persistence Baseline")
    
    comparison = evaluator.compare_models(lstm_results, persistence_results)
    
    print(f"\n{'='*50}")
    print("📈 IMPROVEMENT ANALYSIS")
    print(f"{'='*50}")
    print(f"Temperature MAE Improvement: {comparison['temperature_MAE_improvement']:.1f}%")
    print(f"Target: {comparison['target_percentage']}%")
    
    if comparison['target_met']:
        print(f"\n✅ SUCCESS: Target achieved!")
        print(f"   The LSTM model outperforms the persistence baseline")
        print(f"   by {comparison['temperature_MAE_improvement']:.1f}%")
    else:
        print(f"\n⚠️ Target not yet achieved.")
        print(f"   Current improvement: {comparison['temperature_MAE_improvement']:.1f}%")
        print(f"   Required: {comparison['target_percentage']}%")
        print(f"   Try increasing epochs to 100 or adjusting model parameters.")
    
    # Save results
    results_df = pd.DataFrame([
        {'Model': 'LSTM', 'Metric': 'Temperature MAE', 'Value': lstm_results['temperature']['MAE'], 'Unit': '°C'},
        {'Model': 'LSTM', 'Metric': 'Temperature RMSE', 'Value': lstm_results['temperature']['RMSE'], 'Unit': '°C'},
        {'Model': 'LSTM', 'Metric': 'Precipitation MAE', 'Value': lstm_results['precipitation']['MAE'], 'Unit': 'mm'},
        {'Model': 'LSTM', 'Metric': 'Precipitation RMSE', 'Value': lstm_results['precipitation']['RMSE'], 'Unit': 'mm'},
        {'Model': 'Persistence', 'Metric': 'Temperature MAE', 'Value': persistence_results['temperature']['MAE'], 'Unit': '°C'},
        {'Model': 'Persistence', 'Metric': 'Temperature RMSE', 'Value': persistence_results['temperature']['RMSE'], 'Unit': '°C'},
        {'Model': 'Persistence', 'Metric': 'Precipitation MAE', 'Value': persistence_results['precipitation']['MAE'], 'Unit': 'mm'},
        {'Model': 'Persistence', 'Metric': 'Precipitation RMSE', 'Value': persistence_results['precipitation']['RMSE'], 'Unit': 'mm'},
    ])
    results_df.to_csv('results/evaluation_results.csv', index=False)
    
    print("\n✅ Training complete! Results saved to 'results/' folder.")
    print("   - results/training_history.png")
    print("   - results/evaluation_results.csv")
    print("   - models/weather_lstm_model.h5")
    print("   - models/preprocessor.pkl")
    
    return lstm_model, preprocessor, lstm_results, comparison


if __name__ == "__main__":
    train_model()