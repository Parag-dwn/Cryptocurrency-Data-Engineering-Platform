
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from loguru import logger
from typing import Tuple, Dict
import joblib
from pathlib import Path


class VolatilityForecaster:
    """Forecast cryptocurrency volatility"""
    
    def __init__(self, models_dir: str = "./data/models"):
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.models = {}
        self.scalers = {}
    
    def calculate_historical_volatility(self, df: pd.DataFrame,
                                       window: int = 30) -> pd.DataFrame:
        """Calculate historical volatility"""
        df_vol = df.copy()
        
        for crypto in df_vol['Crypto'].unique():
            mask = df_vol['Crypto'] == crypto
            returns = df_vol.loc[mask, 'Daily_Return']
            
            # Rolling volatility (annualized)
            df_vol.loc[mask, f'Volatility_{window}d'] = \
                returns.rolling(window=window).std() * np.sqrt(252) * 100
        
        logger.info(f"Historical volatility calculated (window={window})")
        return df_vol
    
    def prepare_volatility_features(self, df: pd.DataFrame,
                                   target_window: int = 30) -> Tuple:
        """Prepare features for volatility forecasting"""
        df_vol = self.calculate_historical_volatility(df, window=target_window)
        
        feature_cols = [
            f'Volatility_{target_window}d',
            'Daily_Return',
            'Volume',
            'RSI_14',
            'ATR_14'
        ]
        
        # Filter valid features
        feature_cols = [col for col in feature_cols if col in df_vol.columns]
        
        df_clean = df_vol.dropna(subset=feature_cols)
        
        X = df_clean[feature_cols[1:]]  # Exclude target
        y = df_clean[feature_cols[0]]   # Target is volatility
        
        return X, y, df_clean['Date'], df_clean['Crypto']
    
    def train_volatility_model(self, X_train, y_train, crypto: str) -> RandomForestRegressor:
        """Train volatility forecasting model"""
        logger.info(f"Training volatility model for {crypto}...")
        
        model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )
        
        model.fit(X_train, y_train)
        
        self.models[f'{crypto}_volatility'] = model
        
        return model
    
    def forecast_volatility(self, model, recent_data: pd.DataFrame,
                          days_ahead: int = 7) -> np.ndarray:
        """Forecast future volatility"""
        predictions = []
        
        for _ in range(days_ahead):
            # Simplified forecasting - in production, use proper recursive forecasting
            pred = model.predict(recent_data.iloc[-1:])
            predictions.append(pred[0])
        
        return np.array(predictions)