
import pandas as pd
import numpy as np
from loguru import logger
from typing import List


class FeatureEngineer:
    """Create features for machine learning and analysis"""
    
    def __init__(self):
        """Initialize FeatureEngineer"""
        logger.info("FeatureEngineer initialized")
    
    def create_returns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate daily and cumulative returns
        
        Args:
            df: DataFrame with price data
            
        Returns:
            DataFrame with return features
        """
        logger.info("Creating return features...")
        df_feat = df.copy()
        
        for crypto in df_feat['Crypto'].unique():
            mask = df_feat['Crypto'] == crypto
            
            # Daily returns
            df_feat.loc[mask, 'Daily_Return'] = df_feat.loc[mask, 'Close'].pct_change()
            
            # Log returns
            df_feat.loc[mask, 'Log_Return'] = np.log(
                df_feat.loc[mask, 'Close'] / df_feat.loc[mask, 'Close'].shift(1)
            )
            
            # Cumulative returns
            df_feat.loc[mask, 'Cumulative_Return'] = (
                (1 + df_feat.loc[mask, 'Daily_Return']).cumprod() - 1
            )
        
        logger.info("✓ Return features created")
        return df_feat
    
    def create_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create technical analysis indicators
        
        Args:
            df: DataFrame with price data
            
        Returns:
            DataFrame with technical indicators
        """
        logger.info("Creating technical indicators...")
        df_feat = df.copy()
        
        for crypto in df_feat['Crypto'].unique():
            mask = df_feat['Crypto'] == crypto
            close_prices = df_feat.loc[mask, 'Close']
            high_prices = df_feat.loc[mask, 'High']
            low_prices = df_feat.loc[mask, 'Low']
            volume = df_feat.loc[mask, 'Volume']
            
            # Simple Moving Averages
            df_feat.loc[mask, 'SMA_7'] = close_prices.rolling(window=7).mean()
            df_feat.loc[mask, 'SMA_21'] = close_prices.rolling(window=21).mean()
            df_feat.loc[mask, 'SMA_50'] = close_prices.rolling(window=50).mean()
            
            # Exponential Moving Averages
            df_feat.loc[mask, 'EMA_12'] = close_prices.ewm(span=12, adjust=False).mean()
            df_feat.loc[mask, 'EMA_26'] = close_prices.ewm(span=26, adjust=False).mean()
            
            # MACD
            df_feat.loc[mask, 'MACD'] = (
                df_feat.loc[mask, 'EMA_12'] - df_feat.loc[mask, 'EMA_26']
            )
            df_feat.loc[mask, 'MACD_Signal'] = (
                df_feat.loc[mask, 'MACD'].ewm(span=9, adjust=False).mean()
            )
            
            # RSI (Relative Strength Index)
            delta = close_prices.diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / loss
            df_feat.loc[mask, 'RSI_14'] = 100 - (100 / (1 + rs))
            
            # Bollinger Bands
            sma_20 = close_prices.rolling(window=20).mean()
            std_20 = close_prices.rolling(window=20).std()
            df_feat.loc[mask, 'BB_Upper'] = sma_20 + (std_20 * 2)
            df_feat.loc[mask, 'BB_Lower'] = sma_20 - (std_20 * 2)
            df_feat.loc[mask, 'BB_Width'] = (
                df_feat.loc[mask, 'BB_Upper'] - df_feat.loc[mask, 'BB_Lower']
            )
            
            # Average True Range (ATR)
            high_low = high_prices - low_prices
            high_close = np.abs(high_prices - close_prices.shift())
            low_close = np.abs(low_prices - close_prices.shift())
            true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
            df_feat.loc[mask, 'ATR_14'] = true_range.rolling(window=14).mean()
            
            # Volume indicators
            df_feat.loc[mask, 'Volume_SMA_20'] = volume.rolling(window=20).mean()
            df_feat.loc[mask, 'Volume_Ratio'] = (
                volume / df_feat.loc[mask, 'Volume_SMA_20']
            )
        
        logger.info("✓ Technical indicators created")
        return df_feat
    
    def create_lag_features(self, df: pd.DataFrame, lags: List[int] = [1, 7, 14, 30]) -> pd.DataFrame:
        """
        Create lagged features
        
        Args:
            df: DataFrame with data
            lags: List of lag periods
            
        Returns:
            DataFrame with lag features
        """
        logger.info(f"Creating lag features for lags: {lags}...")
        df_feat = df.copy()
        
        for crypto in df_feat['Crypto'].unique():
            mask = df_feat['Crypto'] == crypto
            
            for lag in lags:
                df_feat.loc[mask, f'Close_Lag_{lag}'] = (
                    df_feat.loc[mask, 'Close'].shift(lag)
                )
                df_feat.loc[mask, f'Volume_Lag_{lag}'] = (
                    df_feat.loc[mask, 'Volume'].shift(lag)
                )
                if 'Daily_Return' in df_feat.columns:
                    df_feat.loc[mask, f'Return_Lag_{lag}'] = (
                        df_feat.loc[mask, 'Daily_Return'].shift(lag)
                    )
        
        logger.info("✓ Lag features created")
        return df_feat
    
    def create_rolling_features(self, df: pd.DataFrame, windows: List[int] = [7, 14, 30]) -> pd.DataFrame:
        """
        Create rolling window features
        
        Args:
            df: DataFrame with data
            windows: List of window sizes
            
        Returns:
            DataFrame with rolling features
        """
        logger.info(f"Creating rolling features for windows: {windows}...")
        df_feat = df.copy()
        
        for crypto in df_feat['Crypto'].unique():
            mask = df_feat['Crypto'] == crypto
            
            for window in windows:
                # Rolling statistics for Close price
                df_feat.loc[mask, f'Close_Rolling_Mean_{window}'] = (
                    df_feat.loc[mask, 'Close'].rolling(window=window).mean()
                )
                df_feat.loc[mask, f'Close_Rolling_Std_{window}'] = (
                    df_feat.loc[mask, 'Close'].rolling(window=window).std()
                )
                df_feat.loc[mask, f'Close_Rolling_Min_{window}'] = (
                    df_feat.loc[mask, 'Close'].rolling(window=window).min()
                )
                df_feat.loc[mask, f'Close_Rolling_Max_{window}'] = (
                    df_feat.loc[mask, 'Close'].rolling(window=window).max()
                )
                
                # Volatility
                if 'Daily_Return' in df_feat.columns:
                    df_feat.loc[mask, f'Volatility_{window}'] = (
                        df_feat.loc[mask, 'Daily_Return'].rolling(window=window).std()
                    )
        
        logger.info("✓ Rolling features created")
        return df_feat
    
    def create_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create time-based features
        
        Args:
            df: DataFrame with Date column
            
        Returns:
            DataFrame with time features
        """
        logger.info("Creating time features...")
        df_feat = df.copy()
        
        df_feat['Year'] = df_feat['Date'].dt.year
        df_feat['Month'] = df_feat['Date'].dt.month
        df_feat['Day'] = df_feat['Date'].dt.day
        df_feat['DayOfWeek'] = df_feat['Date'].dt.dayofweek
        df_feat['Quarter'] = df_feat['Date'].dt.quarter
        df_feat['IsMonthStart'] = df_feat['Date'].dt.is_month_start.astype(int)
        df_feat['IsMonthEnd'] = df_feat['Date'].dt.is_month_end.astype(int)
        
        logger.info("✓ Time features created")
        return df_feat
    
    def engineer_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create all features (main method)
        
        Args:
            df: DataFrame with raw data
            
        Returns:
            DataFrame with all engineered features
        """
        logger.info("\n" + "="*60)
        logger.info("Starting feature engineering pipeline...")
        logger.info("="*60)
        
        df_feat = df.copy()
        
        # Create features in sequence
        df_feat = self.create_returns(df_feat)
        df_feat = self.create_technical_indicators(df_feat)
        df_feat = self.create_lag_features(df_feat)
        df_feat = self.create_rolling_features(df_feat)
        df_feat = self.create_time_features(df_feat)
        
        # Remove rows with NaN created by rolling windows
        initial_rows = len(df_feat)
        df_feat = df_feat.dropna()
        rows_removed = initial_rows - len(df_feat)
        
        logger.info("\n" + "="*60)
        logger.info("✓ Feature engineering complete!")
        logger.info(f"  Total features: {len(df_feat.columns)}")
        logger.info(f"  Records: {len(df_feat):,}")
        logger.info(f"  Rows removed (NaN): {rows_removed:,}")
        logger.info("="*60 + "\n")
        
        return df_feat


# Test the module
if __name__ == "__main__":
    # Setup logging
    logger.remove()
    logger.add(
        lambda msg: print(msg, end=""),
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
        level="INFO"
    )
    
    # Create sample data
    import pandas as pd
    dates = pd.date_range('2024-01-01', periods=100)
    
    sample_data = pd.DataFrame({
        'Date': dates,
        'Open': np.random.uniform(100, 200, 100),
        'High': np.random.uniform(200, 300, 100),
        'Low': np.random.uniform(50, 100, 100),
        'Close': np.random.uniform(100, 200, 100),
        'Adj Close': np.random.uniform(100, 200, 100),
        'Volume': np.random.uniform(1000000, 2000000, 100),
        'Crypto': ['Bitcoin'] * 100
    })
    
    # Engineer features
    engineer = FeatureEngineer()
    features_df = engineer.engineer_all_features(sample_data)
    
    print("\nCreated features:")
    print(features_df.columns.tolist())
    print(f"\nShape: {features_df.shape}")