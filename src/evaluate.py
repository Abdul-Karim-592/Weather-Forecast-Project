"""
Evaluation metrics for weather forecasting models
"""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class WeatherEvaluator:
    """Evaluate weather forecasting models"""
    
    def calculate_mae(self, y_true, y_pred):
        return mean_absolute_error(y_true.flatten(), y_pred.flatten())
    
    def calculate_rmse(self, y_true, y_pred):
        return np.sqrt(mean_squared_error(y_true.flatten(), y_pred.flatten()))
    
    def calculate_improvement(self, model_error, baseline_error):
        if baseline_error == 0:
            return 0
        return (baseline_error - model_error) / baseline_error * 100
    
    def evaluate_model(self, y_true_temp, y_pred_temp, y_true_precip, y_pred_precip):
        results = {
            'temperature': {
                'MAE': self.calculate_mae(y_true_temp, y_pred_temp),
                'RMSE': self.calculate_rmse(y_true_temp, y_pred_temp),
                'unit': '°C'
            },
            'precipitation': {
                'MAE': self.calculate_mae(y_true_precip, y_pred_precip),
                'RMSE': self.calculate_rmse(y_true_precip, y_pred_precip),
                'unit': 'mm'
            }
        }
        return results
    
    def compare_models(self, lstm_results, persistence_results):
        temp_improvement = self.calculate_improvement(
            lstm_results['temperature']['MAE'],
            persistence_results['temperature']['MAE']
        )
        
        comparison = {
            'temperature_MAE_improvement': temp_improvement,
            'target_met': temp_improvement >= config.TARGET_IMPROVEMENT,
            'target_percentage': config.TARGET_IMPROVEMENT
        }
        return comparison
    
    def print_results(self, results, model_name="Model"):
        print(f"\n{'='*50}")
        print(f"{model_name} Results")
        print(f"{'='*50}")
        print(f"🌡️ Temperature MAE: {results['temperature']['MAE']:.3f}°C")
        print(f"🌡️ Temperature RMSE: {results['temperature']['RMSE']:.3f}°C")
        print(f"🌧️ Precipitation MAE: {results['precipitation']['MAE']:.3f}mm")
        print(f"🌧️ Precipitation RMSE: {results['precipitation']['RMSE']:.3f}mm")