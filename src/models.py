"""
LSTM model definition for weather forecasting
"""

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import numpy as np
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class WeatherLSTMModel:
    """LSTM model for multi-step weather forecasting"""
    
    def __init__(self, lookback_steps=None, prediction_steps=None, 
                 n_features=None, lstm_units=None):
        self.lookback_steps = lookback_steps or config.LOOKBACK_STEPS
        self.prediction_steps = prediction_steps or config.PREDICTION_STEPS
        self.n_features = n_features
        self.lstm_units = lstm_units or config.LSTM_UNITS
        self.dropout_rate = config.DROPOUT_RATE
        self.learning_rate = config.LEARNING_RATE
        self.model = None
        
    def build_model(self):
        """Build the LSTM model architecture"""
        if self.n_features is None:
            raise ValueError("n_features must be set before building model")
        
        print("\n" + "="*50)
        print("🧠 BUILDING LSTM MODEL")
        print("="*50)
        print(f"Input shape: ({self.lookback_steps}, {self.n_features})")
        print(f"Output shape: ({self.prediction_steps},) for each variable")
        print(f"LSTM units: {self.lstm_units} → {self.lstm_units // 2}")
        
        inputs = Input(shape=(self.lookback_steps, self.n_features), name='input')
        
        x = LSTM(self.lstm_units, return_sequences=True, name='lstm_1')(inputs)
        x = Dropout(self.dropout_rate, name='dropout_1')(x)
        x = LSTM(self.lstm_units // 2, return_sequences=False, name='lstm_2')(x)
        x = Dropout(self.dropout_rate, name='dropout_2')(x)
        
        temp_output = Dense(self.prediction_steps, name='temperature', activation='linear')(x)
        precip_output = Dense(self.prediction_steps, name='precipitation', activation='relu')(x)
        
        self.model = Model(inputs=inputs, outputs=[temp_output, precip_output])
        
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss={'temperature': 'mse', 'precipitation': 'mse'},
            metrics={'temperature': ['mae'], 'precipitation': ['mae']}
        )
        
        print("✅ Model built successfully!")
        self.model.summary()
        
        return self.model
    
    def train(self, X_train, y_temp_train, y_precip_train,
              X_val, y_temp_val, y_precip_val,
              epochs=None, batch_size=None):
        """Train the LSTM model"""
        epochs = epochs or config.EPOCHS
        batch_size = batch_size or config.BATCH_SIZE
        
        if self.model is None:
            self.build_model()
        
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=config.PATIENCE, 
                         restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, 
                            min_lr=1e-6, verbose=1),
            ModelCheckpoint(filepath='models/best_model.h5', monitor='val_loss',
                          save_best_only=True, verbose=0)
        ]
        
        print("\n" + "="*50)
        print("🏋️ TRAINING LSTM MODEL")
        print("="*50)
        print(f"Training samples: {X_train.shape[0]}")
        print(f"Validation samples: {X_val.shape[0]}")
        print(f"Epochs: {epochs}")
        print("-"*50)
        
        history = self.model.fit(
            X_train,
            {'temperature': y_temp_train, 'precipitation': y_precip_train},
            validation_data=(X_val, {'temperature': y_temp_val, 'precipitation': y_precip_val}),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        print("\n✅ Training completed!")
        return history
    
    def predict(self, X):
        """Make predictions for new data"""
        if self.model is None:
            raise ValueError("Model not built. Please train first.")
        predictions = self.model.predict(X, verbose=0)
        return predictions[0], predictions[1]
    
    def save_model(self, filepath='models/weather_lstm_model.h5'):
        """Save the trained model"""
        if self.model:
            self.model.save(filepath)
            print(f"✅ Model saved to {filepath}")
    
    def load_model(self, filepath='models/weather_lstm_model.h5'):
        """Load a saved model"""
        from tensorflow.keras.models import load_model as keras_load_model
        self.model = keras_load_model(filepath)
        print(f"✅ Model loaded from {filepath}")
        
        # Infer parameters from loaded model
        self.n_features = self.model.input_shape[2]
        self.lookback_steps = self.model.input_shape[1]
        self.prediction_steps = self.model.output_shape[1]
        print(f"   Loaded model info: lookback={self.lookback_steps}, "
              f"n_features={self.n_features}, pred_steps={self.prediction_steps}")


class PersistenceModel:
    """Baseline persistence model for comparison"""
    
    def __init__(self, prediction_steps=None):
        self.prediction_steps = prediction_steps or config.PREDICTION_STEPS
    
    def predict(self, last_temp, last_precip):
        """Predict future values as repeated last known values"""
        temp_predictions = np.full(self.prediction_steps, last_temp)
        precip_predictions = np.full(self.prediction_steps, last_precip)
        return temp_predictions, precip_predictions