
import pandas as pd
import numpy as np
from pathlib import Path
from loguru import logger
import joblib
from datetime import datetime, timedelta
from typing import Tuple, List, Dict
from sklearn.preprocessing import StandardScaler


class PredictionService:
    """Service for making cryptocurrency price predictions"""
    
    def __init__(self, models_dir: str = "./data/models"):
        """
        Initialize PredictionService
        
        Args:
            models_dir: Directory containing trained models
        """
        self.models_dir = Path(models_dir)
        logger.info(f"PredictionService initialized, models dir: {self.models_dir}")
    
    def load_model_and_scaler(self, crypto: str, model_type: str = 'xgb') -> Tuple:
        """
        Load trained model and scaler
        
        Args:
            crypto: Cryptocurrency name
            model_type: Type of model ('xgb', 'rf', 'linear')
            
        Returns:
            Tuple of (model, scaler) or (None, None) if not found
        """
        model_path = self.models_dir / f"{crypto}_{model_type}.joblib"
        scaler_path = self.models_dir / f"{crypto}_scaler.joblib"
        
        if not model_path.exists():
            logger.error(f"Model not found: {model_path}")
            return None, None
        
        if not scaler_path.exists():
            logger.error(f"Scaler not found: {scaler_path}")
            return None, None
        
        try:
            model = joblib.load(model_path)
            scaler = joblib.load(scaler_path)
            logger.info(f"✓ Loaded {model_type} model for {crypto}")
            return model, scaler
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            return None, None
    
    def prepare_prediction_features(self, df: pd.DataFrame, crypto: str) -> pd.DataFrame:
        """
        Prepare features for prediction from recent data
        
        Args:
            df: DataFrame with feature data
            crypto: Cryptocurrency name
            
        Returns:
            DataFrame with features for prediction
        """
        crypto_data = df[df['Crypto'] == crypto].sort_values('Date')
        
        if len(crypto_data) == 0:
            raise ValueError(f"No data found for {crypto}")
        
        # Get the most recent complete record
        recent_data = crypto_data.dropna().tail(1)
        
        if len(recent_data) == 0:
            raise ValueError(f"No complete data found for {crypto}")
        
        return recent_data
    
    def create_future_features(self, last_features: pd.DataFrame, 
                              days_ahead: int = 7) -> pd.DataFrame:
        """
        Create features for future predictions
        Uses the last known features and makes reasonable assumptions
        
        Args:
            last_features: Last known feature values
            days_ahead: Number of days to predict
            
        Returns:
            DataFrame with features for each future day
        """
        future_features = []
        
        for day in range(1, days_ahead + 1):
            # Copy last features
            features = last_features.copy()
            
            # Adjust time-based features if they exist
            if 'DayOfWeek' in features.columns:
                features['DayOfWeek'] = (features['DayOfWeek'].iloc[0] + day) % 7
            
            if 'Day' in features.columns:
                # Simplified - doesn't account for month boundaries
                features['Day'] = min(features['Day'].iloc[0] + day, 28)
            
            future_features.append(features)
        
        return pd.concat(future_features, ignore_index=True)
    
    def predict_future_prices(self, df: pd.DataFrame, crypto: str, 
                             days_ahead: int = 7, 
                             model_type: str = 'xgb') -> Dict:
        """
        Predict future prices for a cryptocurrency
        
        Args:
            df: DataFrame with feature data
            crypto: Cryptocurrency name
            days_ahead: Number of days to predict (1-30)
            model_type: Type of model to use
            
        Returns:
            Dictionary with predictions and metadata
        """
        logger.info(f"Predicting {days_ahead} days ahead for {crypto} using {model_type}")
        
        # Validate days_ahead
        if days_ahead < 1 or days_ahead > 30:
            raise ValueError("days_ahead must be between 1 and 30")
        
        # Load model and scaler
        model, scaler = self.load_model_and_scaler(crypto, model_type)
        
        if model is None or scaler is None:
            raise ValueError(f"Model or scaler not found for {crypto}")
        
        # Get recent data
        crypto_data = df[df['Crypto'] == crypto].sort_values('Date')
        
        if len(crypto_data) == 0:
            raise ValueError(f"No data found for {crypto}")
        
        # Get last known price and date
        last_date = crypto_data['Date'].iloc[-1]
        last_price = crypto_data['Close'].iloc[-1]
        
        # Prepare features
        exclude_cols = ['Date', 'Crypto', 'Close', 'Adj Close']
        feature_cols = [col for col in crypto_data.columns 
                       if col not in exclude_cols and 
                       pd.api.types.is_numeric_dtype(crypto_data[col])]
        
        # Get last complete record
        last_complete = crypto_data.dropna(subset=feature_cols).tail(1)
        
        if len(last_complete) == 0:
            raise ValueError(f"No complete feature data for {crypto}")
        
        # Extract features
        X_last = last_complete[feature_cols]
        
        # Make predictions iteratively
        predictions = []
        confidence_intervals = []
        
        current_features = X_last.copy()
        
        for day in range(1, days_ahead + 1):
            # Scale features
            X_scaled = scaler.transform(current_features)
            
            # Predict
            pred_price = model.predict(X_scaled)[0]
            
            # Calculate confidence interval (simplified - based on model uncertainty)
            # In production, use proper prediction intervals
            std_dev = last_price * 0.02  # Assume 2% standard deviation
            lower_bound = pred_price - (1.96 * std_dev)
            upper_bound = pred_price + (1.96 * std_dev)
            
            pred_date = last_date + timedelta(days=day)
            
            predictions.append({
                'date': pred_date.strftime('%Y-%m-%d'),
                'predicted_price': float(pred_price),
                'lower_bound': float(max(0, lower_bound)),
                'upper_bound': float(upper_bound),
                'day_ahead': day
            })
            
            # Update features for next prediction (simplified approach)
            # In production, use proper feature propagation
            current_features = X_last.copy()
        
        result = {
            'crypto': crypto,
            'model_type': model_type,
            'last_actual_date': last_date.strftime('%Y-%m-%d'),
            'last_actual_price': float(last_price),
            'predictions': predictions,
            'days_predicted': days_ahead,
            'generated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        logger.info(f"✓ Generated {days_ahead} predictions for {crypto}")
        
        return result
    
    def get_prediction_summary(self, predictions: Dict) -> pd.DataFrame:
        """
        Convert predictions to DataFrame for easy viewing
        
        Args:
            predictions: Prediction results dictionary
            
        Returns:
            DataFrame with predictions
        """
        pred_df = pd.DataFrame(predictions['predictions'])
        pred_df['date'] = pd.to_datetime(pred_df['date'])
        return pred_df
    
    def calculate_price_trend(self, predictions: Dict) -> str:
        """
        Calculate overall price trend from predictions
        
        Args:
            predictions: Prediction results dictionary
            
        Returns:
            Trend description
        """
        first_pred = predictions['predictions'][0]['predicted_price']
        last_pred = predictions['predictions'][-1]['predicted_price']
        
        change_pct = ((last_pred - first_pred) / first_pred) * 100
        
        if change_pct > 5:
            return f"Strong Uptrend (+{change_pct:.1f}%)"
        elif change_pct > 0:
            return f"Uptrend (+{change_pct:.1f}%)"
        elif change_pct > -5:
            return f"Downtrend ({change_pct:.1f}%)"
        else:
            return f"Strong Downtrend ({change_pct:.1f}%)"
    
    def save_predictions(self, predictions: Dict, output_dir: str = "./reports/predictions"):
        """
        Save predictions to file
        
        Args:
            predictions: Prediction results
            output_dir: Directory to save predictions
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        crypto = predictions['crypto']
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = output_path / f"{crypto}_predictions_{timestamp}.csv"
        
        pred_df = self.get_prediction_summary(predictions)
        pred_df.to_csv(filename, index=False)
        
        logger.info(f"✓ Predictions saved to {filename}")
        
        return filename


# Test the module
if __name__ == "__main__":
    # Setup logging
    logger.remove()
    logger.add(
        lambda msg: print(msg, end=""),
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
        level="INFO"
    )
    
    print("PredictionService module loaded successfully!")
    print("\nUsage:")
    print("  service = PredictionService()")
    print("  predictions = service.predict_future_prices(df, 'bitcoin', days_ahead=7)")