"""
Utility functions for the weather forecasting project
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def ensure_directory_exists(directory_path):
    """Create directory if it doesn't exist"""
    if not os.path.exists(directory_path):
        os.makedirs(directory_path)
        print(f"Created directory: {directory_path}")


def plot_training_history(history, save_path=None):
    """Plot training and validation loss curves"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss plot
    axes[0].plot(history.history['loss'], label='Training Loss', linewidth=2)
    axes[0].plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    axes[0].set_title('Model Loss (MSE)', fontsize=14)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # MAE plot
    if 'temperature_mae' in history.history:
        axes[1].plot(history.history['temperature_mae'], label='Training MAE', linewidth=2)
        axes[1].plot(history.history['val_temperature_mae'], label='Validation MAE', linewidth=2)
        axes[1].set_title('Temperature MAE', fontsize=14)
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('MAE (°C)')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Training plot saved to: {save_path}")
    
    plt.close()


def plot_predictions(y_true_temp, y_pred_temp, y_true_precip, y_pred_precip, 
                     timestamps=None, save_path=None):
    """Plot actual vs predicted values"""
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    # Temperature plot
    axes[0].plot(y_true_temp, label='Actual Temperature', color='blue', linewidth=2)
    axes[0].plot(y_pred_temp, label='Predicted Temperature', color='red', linestyle='--', linewidth=2)
    axes[0].set_title('48-Hour Temperature Forecast: Actual vs Predicted', fontsize=14)
    axes[0].set_xlabel('Time Step (3-hour intervals)')
    axes[0].set_ylabel('Temperature (°C)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Precipitation plot
    axes[1].plot(y_true_precip, label='Actual Precipitation', color='green', linewidth=2)
    axes[1].plot(y_pred_precip, label='Predicted Precipitation', color='orange', linestyle='--', linewidth=2)
    axes[1].set_title('48-Hour Precipitation Forecast: Actual vs Predicted', fontsize=14)
    axes[1].set_xlabel('Time Step (3-hour intervals)')
    axes[1].set_ylabel('Precipitation (mm)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    if timestamps:
        tick_positions = list(range(0, len(timestamps), 8))
        tick_labels = [timestamps[i] for i in tick_positions if i < len(timestamps)]
        axes[0].set_xticks(tick_positions)
        axes[0].set_xticklabels(tick_labels, rotation=45)
        axes[1].set_xticks(tick_positions)
        axes[1].set_xticklabels(tick_labels, rotation=45)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Prediction plot saved to: {save_path}")
    
    plt.close()


def plot_error_distribution(errors_temp, errors_precip, save_path=None):
    """Plot error distributions"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Temperature errors
    axes[0].hist(errors_temp, bins=30, edgecolor='black', alpha=0.7, color='blue')
    axes[0].axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero Error')
    axes[0].axvline(x=np.mean(errors_temp), color='green', linestyle='-', linewidth=2,
                    label=f'Mean: {np.mean(errors_temp):.2f}°C')
    axes[0].set_title('Temperature Prediction Errors Distribution', fontsize=14)
    axes[0].set_xlabel('Error (°C)')
    axes[0].set_ylabel('Frequency')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Precipitation errors
    axes[1].hist(errors_precip, bins=30, edgecolor='black', alpha=0.7, color='green')
    axes[1].axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero Error')
    axes[1].axvline(x=np.mean(errors_precip), color='blue', linestyle='-', linewidth=2,
                    label=f'Mean: {np.mean(errors_precip):.3f}mm')
    axes[1].set_title('Precipitation Prediction Errors Distribution', fontsize=14)
    axes[1].set_xlabel('Error (mm)')
    axes[1].set_ylabel('Frequency')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Error distribution plot saved to: {save_path}")
    
    plt.close()


def set_plot_style():
    """Set consistent plotting style"""
    plt.style.use('seaborn-v0_8-darkgrid')
    sns.set_palette("husl")