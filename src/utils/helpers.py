import pandas as pd
import numpy as np
from typing import Dict, List, Any, Union
from datetime import datetime, timedelta
import json
from pathlib import Path


def save_json(data: Dict, filepath: str):
    """Save dictionary to JSON file"""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)


def load_json(filepath: str) -> Dict:
    """Load JSON file to dictionary"""
    with open(filepath, 'r') as f:
        return json.load(f)


def calculate_percentage_change(current: float, previous: float) -> float:
    """Calculate percentage change"""
    if previous == 0:
        return 0.0
    return ((current - previous) / previous) * 100


def format_large_number(num: float) -> str:
    """Format large numbers with abbreviations"""
    if num >= 1e12:
        return f"${num/1e12:.2f}T"
    elif num >= 1e9:
        return f"${num/1e9:.2f}B"
    elif num >= 1e6:
        return f"${num/1e6:.2f}M"
    elif num >= 1e3:
        return f"${num/1e3:.2f}K"
    else:
        return f"${num:.2f}"


def get_date_range(days: int) -> tuple:
    """Get date range for last N days"""
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days)
    return start_date, end_date


def resample_data(df: pd.DataFrame, freq: str = 'W') -> pd.DataFrame:
    """
    Resample time series data
    
    Args:
        df: DataFrame with Date index
        freq: Frequency ('D' daily, 'W' weekly, 'M' monthly)
    """
    df_copy = df.copy()
    df_copy = df_copy.set_index('Date')
    
    resampled = df_copy.resample(freq).agg({
        'Open': 'first',
        'High': 'max',
        'Low': 'min',
        'Close': 'last',
        'Volume': 'sum'
    }).dropna()
    
    return resampled.reset_index()


def calculate_drawdown(prices: pd.Series) -> pd.Series:
    """Calculate drawdown from peak"""
    cummax = prices.cummax()
    drawdown = (prices - cummax) / cummax
    return drawdown


def calculate_sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.02) -> float:
    """
    Calculate Sharpe ratio
    
    Args:
        returns: Series of returns
        risk_free_rate: Annual risk-free rate
    """
    daily_rf = risk_free_rate / 252  # Convert to daily
    excess_returns = returns - daily_rf
    
    if excess_returns.std() == 0:
        return 0.0
    
    sharpe = (excess_returns.mean() / excess_returns.std()) * np.sqrt(252)
    return sharpe


def calculate_sortino_ratio(returns: pd.Series, risk_free_rate: float = 0.02) -> float:
    """Calculate Sortino ratio (downside deviation)"""
    daily_rf = risk_free_rate / 252
    excess_returns = returns - daily_rf
    
    downside_returns = excess_returns[excess_returns < 0]
    
    if len(downside_returns) == 0 or downside_returns.std() == 0:
        return 0.0
    
    sortino = (excess_returns.mean() / downside_returns.std()) * np.sqrt(252)
    return sortino


def calculate_max_drawdown(prices: pd.Series) -> float:
    """Calculate maximum drawdown"""
    drawdown = calculate_drawdown(prices)
    return drawdown.min()


def normalize_data(data: pd.Series, method: str = 'minmax') -> pd.Series:
    """
    Normalize data
    
    Args:
        data: Series to normalize
        method: 'minmax' or 'zscore'
    """
    if method == 'minmax':
        return (data - data.min()) / (data.max() - data.min())
    elif method == 'zscore':
        return (data - data.mean()) / data.std()
    else:
        raise ValueError(f"Unknown normalization method: {method}")


def detect_outliers_iqr(data: pd.Series, threshold: float = 1.5) -> pd.Series:
    """Detect outliers using IQR method"""
    Q1 = data.quantile(0.25)
    Q3 = data.quantile(0.75)
    IQR = Q3 - Q1
    
    lower_bound = Q1 - threshold * IQR
    upper_bound = Q3 + threshold * IQR
    
    return (data < lower_bound) | (data > upper_bound)


def create_lag_features(df: pd.DataFrame, column: str, lags: List[int]) -> pd.DataFrame:
    """Create lag features for a column"""
    df_copy = df.copy()
    
    for lag in lags:
        df_copy[f'{column}_lag_{lag}'] = df_copy[column].shift(lag)
    
    return df_copy


def create_rolling_features(df: pd.DataFrame, column: str, windows: List[int]) -> pd.DataFrame:
    """Create rolling window features"""
    df_copy = df.copy()
    
    for window in windows:
        df_copy[f'{column}_rolling_mean_{window}'] = df_copy[column].rolling(window=window).mean()
        df_copy[f'{column}_rolling_std_{window}'] = df_copy[column].rolling(window=window).std()
        df_copy[f'{column}_rolling_min_{window}'] = df_copy[column].rolling(window=window).min()
        df_copy[f'{column}_rolling_max_{window}'] = df_copy[column].rolling(window=window).max()
    
    return df_copy


def get_performance_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Calculate comprehensive performance metrics"""
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    # MAPE (Mean Absolute Percentage Error)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    
    # Directional Accuracy
    direction_true = np.diff(y_true) > 0
    direction_pred = np.diff(y_pred) > 0
    directional_accuracy = np.mean(direction_true == direction_pred) * 100
    
    return {
        'mse': float(mse),
        'rmse': float(rmse),
        'mae': float(mae),
        'r2': float(r2),
        'mape': float(mape),
        'directional_accuracy': float(directional_accuracy)
    }


def save_dataframe(df: pd.DataFrame, filepath: str, format: str = 'csv'):
    """Save DataFrame to file"""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    if format == 'csv':
        df.to_csv(filepath, index=False)
    elif format == 'parquet':
        df.to_parquet(filepath, index=False)
    elif format == 'excel':
        df.to_excel(filepath, index=False)
    else:
        raise ValueError(f"Unsupported format: {format}")


def load_dataframe(filepath: str, format: str = None) -> pd.DataFrame:
    """Load DataFrame from file"""
    filepath = Path(filepath)
    
    if format is None:
        format = filepath.suffix[1:]  # Get extension without dot
    
    if format == 'csv':
        return pd.read_csv(filepath)
    elif format == 'parquet':
        return pd.read_parquet(filepath)
    elif format == 'excel' or format == 'xlsx':
        return pd.read_excel(filepath)
    else:
        raise ValueError(f"Unsupported format: {format}")
