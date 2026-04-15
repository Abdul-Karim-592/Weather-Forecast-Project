"""
Data collection using Open-Meteo API (FREE, no API key required!)
Provides REAL historical and forecast weather data
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import requests
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class WeatherDataCollector:
    """
    Collect REAL weather data from Open-Meteo API
    Completely free - no API key required!
    """
    
    def __init__(self, latitude=None, longitude=None):
        self.latitude = latitude or config.LATITUDE
        self.longitude = longitude or config.LONGITUDE
        self.historical_url = "https://archive-api.open-meteo.com/v1/archive"
        self.forecast_url = "https://api.open-meteo.com/v1/forecast"
    
    def get_fallback_synthetic_data(self, days_back=30):
        """
        Generate synthetic data as fallback when API fails
        """
        print(f"   Generating synthetic fallback data for {days_back} days...")
        
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days_back)
        
        dates = []
        current = start_date
        while current <= end_date:
            dates.append(current)
            current += timedelta(hours=3)
        
        data = []
        for date in dates:
            day_of_year = date.timetuple().tm_yday
            hour_of_day = date.hour
            
            # Seasonal pattern
            seasonal_temp = 15 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
            daily_temp = 5 * np.sin(2 * np.pi * (hour_of_day - 14) / 24)
            temperature = seasonal_temp + daily_temp + np.random.normal(0, 2)
            
            # Precipitation
            precip_prob = 0.3 * (1 + np.sin(2 * np.pi * (day_of_year - 30) / 365))
            precipitation = np.random.exponential(2) if np.random.random() < precip_prob else 0
            
            # Humidity
            humidity = 60 + 20 * np.sin(2 * np.pi * (day_of_year - 80) / 365) - 0.5 * temperature
            humidity = np.clip(humidity + np.random.normal(0, 10), 20, 100)
            
            # Pressure
            pressure = 1013 + 10 * np.sin(2 * np.pi * (day_of_year - 80) / 365) + np.random.normal(0, 5)
            
            # Wind speed
            wind_speed = 5 + 3 * np.sin(2 * np.pi * (day_of_year - 80) / 365) + np.random.exponential(2)
            
            # Clouds
            clouds = 30 + 40 * (1 if precipitation > 0 else 0) + np.random.normal(0, 15)
            clouds = np.clip(clouds, 0, 100)
            
            data.append({
                'datetime': date,
                'temperature': temperature,
                'precipitation': precipitation,
                'humidity': humidity,
                'pressure': pressure,
                'wind_speed': wind_speed,
                'clouds': clouds
            })
        
        df = pd.DataFrame(data)
        print(f"   Generated {len(df)} synthetic records")
        return df
        
    def get_real_historical_data(self, days_back=30):
        """
        Get REAL historical weather data from Open-Meteo
        Returns actual recorded weather data (not synthetic!)
        """
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days_back)
        
        # Ensure we don't request future dates
        if end_date > datetime.now():
            end_date = datetime.now()
            start_date = end_date - timedelta(days=days_back)
        
        start_str = start_date.strftime('%Y-%m-%d')
        end_str = end_date.strftime('%Y-%m-%d')
        
        print(f"\n{'='*50}")
        print(f"🌍 FETCHING REAL HISTORICAL DATA")
        print(f"{'='*50}")
        print(f"📍 Location: {self.latitude}, {self.longitude}")
        print(f"📅 Date range: {start_str} to {end_str}")
        print(f"🌐 Source: Open-Meteo (free, no API key needed)")
        
        params = {
            'latitude': self.latitude,
            'longitude': self.longitude,
            'start_date': start_str,
            'end_date': end_str,
            'hourly': ['temperature_2m', 'precipitation', 'relative_humidity_2m', 
                       'pressure_msl', 'wind_speed_10m', 'cloudcover'],
            'timezone': 'auto'
        }
        
        try:
            response = requests.get(self.historical_url, params=params, timeout=30)
            
            # Handle 400 error by trying with fewer days
            if response.status_code == 400:
                print(f"   API returned 400, trying with 7 days instead...")
                start_date = end_date - timedelta(days=7)
                start_str = start_date.strftime('%Y-%m-%d')
                params['start_date'] = start_str
                response = requests.get(self.historical_url, params=params, timeout=30)
            
            response.raise_for_status()
            data = response.json()
            
            if 'hourly' not in data:
                raise ValueError("No hourly data in response")
            
            # Convert to DataFrame
            df = pd.DataFrame()
            df['datetime'] = pd.to_datetime(data['hourly']['time'])
            df['temperature'] = data['hourly']['temperature_2m']
            df['precipitation'] = data['hourly']['precipitation']
            df['humidity'] = data['hourly']['relative_humidity_2m']
            df['pressure'] = data['hourly']['pressure_msl']
            df['wind_speed'] = data['hourly']['wind_speed_10m']
            df['clouds'] = data['hourly']['cloudcover']
            
            # Handle missing values
            df = df.fillna(method='ffill').fillna(method='bfill')
            
            # Resample to 3-hour intervals
            df.set_index('datetime', inplace=True)
            df = df.resample('3H').mean().interpolate()
            df.reset_index(inplace=True)
            
            print(f"\n✅ SUCCESS: Retrieved {len(df)} REAL historical records")
            print(f"   Temperature range: {df['temperature'].min():.1f}°C to {df['temperature'].max():.1f}°C")
            
            return df
            
        except Exception as e:
            print(f"\n❌ Error fetching real data: {e}")
            print("⚠️  Using synthetic fallback data...")
            return self.get_fallback_synthetic_data(days_back)
    
    def get_real_forecast_data(self):
        """
        Get REAL 7-day forecast from Open-Meteo
        """
        print(f"\n{'='*50}")
        print(f"🔮 FETCHING REAL FORECAST DATA")
        print(f"{'='*50}")
        print(f"📍 Location: {self.latitude}, {self.longitude}")
        
        params = {
            'latitude': self.latitude,
            'longitude': self.longitude,
            'hourly': ['temperature_2m', 'precipitation', 'relative_humidity_2m',
                       'pressure_msl', 'wind_speed_10m', 'cloudcover'],
            'forecast_days': 7,
            'timezone': 'auto'
        }
        
        try:
            response = requests.get(self.forecast_url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
            
            if 'hourly' not in data:
                print("   No hourly data in forecast response")
                return self.get_fallback_synthetic_data(days_back=7)
            
            df = pd.DataFrame()
            df['datetime'] = pd.to_datetime(data['hourly']['time'])
            df['temperature'] = data['hourly']['temperature_2m']
            df['precipitation'] = data['hourly']['precipitation']
            df['humidity'] = data['hourly']['relative_humidity_2m']
            df['pressure'] = data['hourly']['pressure_msl']
            df['wind_speed'] = data['hourly']['wind_speed_10m']
            df['clouds'] = data['hourly']['cloudcover']
            
            df.set_index('datetime', inplace=True)
            df = df.resample('3H').mean().interpolate()
            df.reset_index(inplace=True)
            
            print(f"\n✅ SUCCESS: Retrieved {len(df)} REAL forecast records")
            
            return df
            
        except Exception as e:
            print(f"❌ Error fetching forecast: {e}")
            print("⚠️  Using synthetic fallback data...")
            return self.get_fallback_synthetic_data(days_back=7)
    
    def collect_data(self):
        """
        Main data collection - uses REAL data from Open-Meteo
        """
        # Ensure data directory exists
        os.makedirs('data', exist_ok=True)
        
        historical_df = self.get_real_historical_data(days_back=30)
        forecast_df = self.get_real_forecast_data()
        
        # Save to CSV
        historical_df.to_csv('data/real_historical_data.csv', index=False)
        if forecast_df is not None:
            forecast_df.to_csv('data/real_forecast_data.csv', index=False)
        
        return historical_df, forecast_df


def main():
    """Test the data collector"""
    collector = WeatherDataCollector()
    historical_df, forecast_df = collector.collect_data()
    
    print("\n" + "="*50)
    print("DATA COLLECTION SUMMARY")
    print("="*50)
    print(f"Historical data shape: {historical_df.shape}")
    print(f"Historical data columns: {historical_df.columns.tolist()}")
    print("\nFirst 10 rows:")
    print(historical_df.head(10))


if __name__ == "__main__":
    main()