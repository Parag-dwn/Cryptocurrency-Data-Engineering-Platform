
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from loguru import logger
import joblib
from pathlib import Path
from typing import Dict, Tuple, List


class CryptoPricePredictor:
    """Machine learning models for cryptocurrency price prediction"""
    
    def __init__(self, models_dir: str = "./data/models"):
        """
        Initialize CryptoPricePredictor
        
        Args:
            models_dir: Directory to save/load models
        """
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.models = {}
        self.scalers = {}
        self.feature_importance = {}
        logger.info(f"CryptoPricePredictor initialized, models dir: {self.models_dir}")
    
    def prepare_data(self, df: pd.DataFrame, crypto: str, 
                     target_col: str = 'Close',
                     feature_cols: List[str] = None) -> Tuple:
        """
        Prepare data for training
        
        Args:
            df: DataFrame with features
            crypto: Cryptocurrency name
            target_col: Target column name
            feature_cols: List of feature columns (if None, use all numeric)
            
        Returns:
            Tuple of (X, y, dates, feature_cols)
        """
        logger.info(f"Preparing data for {crypto}...")
        
        crypto_data = df[df['Crypto'] == crypto].sort_values('Date').copy()
        
        # Default feature columns if not specified
        if feature_cols is None:
            # Exclude non-feature columns
            exclude_cols = ['Date', 'Crypto', target_col, 'Adj Close']
            feature_cols = [col for col in crypto_data.columns 
                          if col not in exclude_cols and 
                          pd.api.types.is_numeric_dtype(crypto_data[col])]
        
        # Remove any remaining NaN
        crypto_data = crypto_data.dropna(subset=feature_cols + [target_col])
        
        if len(crypto_data) == 0:
            raise ValueError(f"No valid data for {crypto} after removing NaN")
        
        X = crypto_data[feature_cols]
        y = crypto_data[target_col]
        dates = crypto_data['Date']
        
        logger.info(f"  Data prepared: {len(X)} samples, {len(feature_cols)} features")
        
        return X, y, dates, feature_cols
    
    def split_data(self, X: pd.DataFrame, y: pd.Series, 
                   test_size: float = 0.2) -> Tuple:
        """
        Split data into train and test sets (time-series aware)
        
        Args:
            X: Feature matrix
            y: Target vector
            test_size: Proportion of test set
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        split_idx = int(len(X) * (1 - test_size))
        
        X_train = X.iloc[:split_idx]
        X_test = X.iloc[split_idx:]
        y_train = y.iloc[:split_idx]
        y_test = y.iloc[split_idx:]
        
        logger.info(f"  Train set: {len(X_train)} samples")
        logger.info(f"  Test set: {len(X_test)} samples")
        
        return X_train, X_test, y_train, y_test
    
    def scale_features(self, X_train: pd.DataFrame, X_test: pd.DataFrame, 
                      crypto: str) -> Tuple:
        """
        Scale features using StandardScaler
        
        Args:
            X_train: Training features
            X_test: Test features
            crypto: Cryptocurrency name
            
        Returns:
            Tuple of (X_train_scaled, X_test_scaled)
        """
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        self.scalers[crypto] = scaler
        
        return X_train_scaled, X_test_scaled
    
    def train_linear_regression(self, X_train, y_train, crypto: str):
        """Train Linear Regression model"""
        logger.info(f"  Training Linear Regression for {crypto}...")
        
        model = LinearRegression()
        model.fit(X_train, y_train)
        
        self.models[f'{crypto}_linear'] = model
        
        return model
    
    def train_random_forest(self, X_train, y_train, crypto: str, 
                           n_estimators: int = 100, max_depth: int = 10):
        """Train Random Forest model"""
        logger.info(f"  Training Random Forest for {crypto}...")
        
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        
        self.models[f'{crypto}_rf'] = model
        
        # Store feature importance
        self.feature_importance[f'{crypto}_rf'] = model.feature_importances_
        
        return model
    
    def train_xgboost(self, X_train, y_train, crypto: str,
                     n_estimators: int = 100, max_depth: int = 5, 
                     learning_rate: float = 0.1):
        """Train XGBoost model"""
        logger.info(f"  Training XGBoost for {crypto}...")
        
        model = XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        
        self.models[f'{crypto}_xgb'] = model
        
        # Store feature importance
        self.feature_importance[f'{crypto}_xgb'] = model.feature_importances_
        
        return model
    
    def evaluate_model(self, model, X_test, y_test, model_name: str) -> Dict:
        """
        Evaluate model performance
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test target
            model_name: Name of the model
            
        Returns:
            Dictionary with evaluation metrics
        """
        y_pred = model.predict(X_test)
        
        metrics = {
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'mae': mean_absolute_error(y_test, y_pred),
            'r2': r2_score(y_test, y_pred),
            'mape': np.mean(np.abs((y_test - y_pred) / y_test)) * 100
        }
        
        logger.info(f"    {model_name} Performance:")
        logger.info(f"      RMSE: ${metrics['rmse']:.2f}")
        logger.info(f"      MAE: ${metrics['mae']:.2f}")
        logger.info(f"      R²: {metrics['r2']:.4f}")
        logger.info(f"      MAPE: {metrics['mape']:.2f}%")
        
        return metrics
    
    def train_all_models(self, df: pd.DataFrame, crypto: str) -> Dict:
        """
        Train all models for a specific cryptocurrency
        
        Args:
            df: DataFrame with features
            crypto: Cryptocurrency name
            
        Returns:
            Dictionary with all model results
        """
        logger.info(f"\n{'='*60}")
        logger.info(f"Training models for {crypto}")
        logger.info(f"{'='*60}")
        
        try:
            # Prepare data
            X, y, dates, feature_cols = self.prepare_data(df, crypto)
            
            # Split data
            X_train, X_test, y_train, y_test = self.split_data(X, y)
            
            # Scale features
            X_train_scaled, X_test_scaled = self.scale_features(X_train, X_test, crypto)
            
            results = {}
            
            # Train Linear Regression
            try:
                lr_model = self.train_linear_regression(X_train_scaled, y_train, crypto)
                results['linear_regression'] = self.evaluate_model(
                    lr_model, X_test_scaled, y_test, "Linear Regression"
                )
            except Exception as e:
                logger.error(f"Error training Linear Regression: {str(e)}")
            
            # Train Random Forest
            try:
                rf_model = self.train_random_forest(X_train_scaled, y_train, crypto)
                results['random_forest'] = self.evaluate_model(
                    rf_model, X_test_scaled, y_test, "Random Forest"
                )
            except Exception as e:
                logger.error(f"Error training Random Forest: {str(e)}")
            
            # Train XGBoost
            try:
                xgb_model = self.train_xgboost(X_train_scaled, y_train, crypto)
                results['xgboost'] = self.evaluate_model(
                    xgb_model, X_test_scaled, y_test, "XGBoost"
                )
            except Exception as e:
                logger.error(f"Error training XGBoost: {str(e)}")
            
            # Save models
            if results:
                self.save_models(crypto)
            
            return results
            
        except Exception as e:
            logger.error(f"Error in train_all_models for {crypto}: {str(e)}")
            return {}
    
    def save_models(self, crypto: str):
        """Save trained models and scalers"""
        try:
            for model_name, model in self.models.items():
                if crypto in model_name:
                    filepath = self.models_dir / f"{model_name}.joblib"
                    joblib.dump(model, filepath)
                    logger.info(f"    Saved model: {filepath.name}")
            
            if crypto in self.scalers:
                scaler_path = self.models_dir / f"{crypto}_scaler.joblib"
                joblib.dump(self.scalers[crypto], scaler_path)
                logger.info(f"    Saved scaler: {scaler_path.name}")
                
        except Exception as e:
            logger.error(f"Error saving models: {str(e)}")
    
    def load_model(self, crypto: str, model_type: str = 'xgb'):
        """Load a trained model"""
        model_path = self.models_dir / f"{crypto}_{model_type}.joblib"
        scaler_path = self.models_dir / f"{crypto}_scaler.joblib"
        
        if model_path.exists() and scaler_path.exists():
            model = joblib.load(model_path)
            scaler = joblib.load(scaler_path)
            logger.info(f"Loaded model and scaler for {crypto}")
            return model, scaler
        else:
            logger.error(f"Model or scaler not found for {crypto}")
            return None, None


# Test the module
if __name__ == "__main__":
    # Setup logging
    logger.remove()
    logger.add(
        lambda msg: print(msg, end=""),
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
        level="INFO"
    )
    
    print("Testing CryptoPricePredictor...")
    print("\nThis is a placeholder test. Use with real data in the pipeline.")