
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller, acf, pacf
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from pathlib import Path
from loguru import logger


class TimeSeriesAnalyzer:
    """Advanced time series analysis"""
    
    def __init__(self, output_dir: str = "./reports/time_series"):
        """
        Initialize TimeSeriesAnalyzer
        
        Args:
            output_dir: Directory to save plots
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"TimeSeriesAnalyzer initialized, output: {self.output_dir}")
    
    def stationarity_test(self, series: pd.Series, name: str = "Series") -> dict:
        """
        Perform Augmented Dickey-Fuller test for stationarity
        
        Args:
            series: Time series data
            name: Name of the series
            
        Returns:
            Dictionary with test results
        """
        logger.info(f"Performing stationarity test for {name}...")
        
        result = adfuller(series.dropna())
        
        output = {
            'test_statistic': result[0],
            'p_value': result[1],
            'critical_values': result[4],
            'is_stationary': result[1] < 0.05
        }
        
        logger.info(f"{name} - ADF Test Results:")
        logger.info(f"  Test Statistic: {output['test_statistic']:.4f}")
        logger.info(f"  P-value: {output['p_value']:.4f}")
        logger.info(f"  Is Stationary: {output['is_stationary']}")
        
        return output
    
    def decompose_series(self, df: pd.DataFrame, crypto: str, period: int = 30):
        """
        Decompose time series into trend, seasonal, and residual components
        
        Args:
            df: DataFrame with time series data
            crypto: Cryptocurrency name
            period: Period for seasonal decomposition
        """
        logger.info(f"Decomposing time series for {crypto}...")
        
        crypto_data = df[df['Crypto'] == crypto].sort_values('Date').set_index('Date')
        
        if len(crypto_data) < period * 2:
            logger.warning(f"Insufficient data for decomposition (need at least {period*2} points)")
            return None
        
        try:
            decomposition = seasonal_decompose(
                crypto_data['Close'], 
                model='multiplicative', 
                period=period,
                extrapolate_trend='freq'
            )
            
            fig, axes = plt.subplots(4, 1, figsize=(15, 12))
            
            crypto_data['Close'].plot(ax=axes[0], title=f'{crypto} - Original Series')
            axes[0].set_ylabel('Price')
            axes[0].grid(True, alpha=0.3)
            
            decomposition.trend.plot(ax=axes[1], title='Trend Component')
            axes[1].set_ylabel('Trend')
            axes[1].grid(True, alpha=0.3)
            
            decomposition.seasonal.plot(ax=axes[2], title='Seasonal Component')
            axes[2].set_ylabel('Seasonal')
            axes[2].grid(True, alpha=0.3)
            
            decomposition.resid.plot(ax=axes[3], title='Residual Component')
            axes[3].set_ylabel('Residual')
            axes[3].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plot_path = self.output_dir / f'{crypto}_decomposition.png'
            plt.savefig(plot_path, dpi=300)
            plt.close()
            
            logger.info(f"✓ Time series decomposition saved to {plot_path}")
            
            return decomposition
            
        except Exception as e:
            logger.error(f"Error in decomposition: {str(e)}")
            return None
    
    def analyze_autocorrelation(self, df: pd.DataFrame, crypto: str, lags: int = 40):
        """
        Analyze autocorrelation and partial autocorrelation
        
        Args:
            df: DataFrame with data
            crypto: Cryptocurrency name
            lags: Number of lags to analyze
        """
        logger.info(f"Analyzing autocorrelation for {crypto}...")
        
        crypto_data = df[df['Crypto'] == crypto].sort_values('Date')
        
        if 'Daily_Return' in crypto_data.columns:
            returns = crypto_data['Daily_Return'].dropna()
        else:
            returns = crypto_data['Close'].pct_change().dropna()
        
        if len(returns) < lags:
            logger.warning(f"Insufficient data for ACF/PACF analysis (need > {lags} points)")
            return None
        
        try:
            acf_values = acf(returns, nlags=min(lags, len(returns)-1))
            pacf_values = pacf(returns, nlags=min(lags, len(returns)-1))
            
            fig, axes = plt.subplots(2, 1, figsize=(12, 8))
            
            # ACF plot
            axes[0].stem(range(len(acf_values)), acf_values)
            axes[0].axhline(y=0, linestyle='--', color='gray')
            axes[0].axhline(y=-1.96/np.sqrt(len(returns)), linestyle='--', color='red')
            axes[0].axhline(y=1.96/np.sqrt(len(returns)), linestyle='--', color='red')
            axes[0].set_title(f'{crypto} - Autocorrelation Function (ACF)', fontweight='bold')
            axes[0].set_xlabel('Lag')
            axes[0].set_ylabel('ACF')
            axes[0].grid(True, alpha=0.3)
            
            # PACF plot
            axes[1].stem(range(len(pacf_values)), pacf_values)
            axes[1].axhline(y=0, linestyle='--', color='gray')
            axes[1].axhline(y=-1.96/np.sqrt(len(returns)), linestyle='--', color='red')
            axes[1].axhline(y=1.96/np.sqrt(len(returns)), linestyle='--', color='red')
            axes[1].set_title(f'{crypto} - Partial Autocorrelation Function (PACF)', fontweight='bold')
            axes[1].set_xlabel('Lag')
            axes[1].set_ylabel('PACF')
            axes[1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plot_path = self.output_dir / f'{crypto}_autocorrelation.png'
            plt.savefig(plot_path, dpi=300)
            plt.close()
            
            logger.info(f"✓ Autocorrelation analysis saved to {plot_path}")
            
            return {'acf': acf_values, 'pacf': pacf_values}
            
        except Exception as e:
            logger.error(f"Error in autocorrelation analysis: {str(e)}")
            return None
