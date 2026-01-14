
import pandas as pd
import numpy as np
from loguru import logger
from typing import List, Optional


class DataTransformer:
    """Transform and reshape cryptocurrency data"""
    
    def __init__(self):
        pass
    
    def pivot_data(self, df: pd.DataFrame, 
                   index: str = 'Date', 
                   columns: str = 'Crypto',
                   values: str = 'Close') -> pd.DataFrame:
        """Pivot data to wide format"""
        try:
            pivoted = df.pivot(index=index, columns=columns, values=values)
            logger.info(f"Data pivoted: {pivoted.shape}")
            return pivoted
        except Exception as e:
            logger.error(f"Error pivoting data: {str(e)}")
            raise
    
    def melt_data(self, df: pd.DataFrame,
                  id_vars: List[str],
                  value_vars: Optional[List[str]] = None) -> pd.DataFrame:
        """Melt data to long format"""
        try:
            melted = pd.melt(df, id_vars=id_vars, value_vars=value_vars)
            logger.info(f"Data melted: {melted.shape}")
            return melted
        except Exception as e:
            logger.error(f"Error melting data: {str(e)}")
            raise
    
    def resample_time_series(self, df: pd.DataFrame,
                            freq: str = 'W',
                            agg_method: str = 'last') -> pd.DataFrame:
        """Resample time series data"""
        df_copy = df.copy()
        df_copy = df_copy.set_index('Date')
        
        agg_dict = {
            'Open': 'first',
            'High': 'max',
            'Low': 'min',
            'Close': agg_method,
            'Volume': 'sum'
        }
        
        # Only include columns that exist
        agg_dict = {k: v for k, v in agg_dict.items() if k in df_copy.columns}
        
        resampled = df_copy.groupby('Crypto').resample(freq).agg(agg_dict).reset_index()
        
        logger.info(f"Data resampled to {freq} frequency: {len(resampled)} records")
        return resampled
    
    def normalize_prices(self, df: pd.DataFrame,
                        method: str = 'first') -> pd.DataFrame:
        """Normalize prices to percentage change from base"""
        df_normalized = df.copy()
        
        for crypto in df_normalized['Crypto'].unique():
            mask = df_normalized['Crypto'] == crypto
            
            if method == 'first':
                base_price = df_normalized.loc[mask, 'Close'].iloc[0]
            elif method == 'min':
                base_price = df_normalized.loc[mask, 'Close'].min()
            elif method == 'max':
                base_price = df_normalized.loc[mask, 'Close'].max()
            else:
                base_price = df_normalized.loc[mask, 'Close'].iloc[0]
            
            df_normalized.loc[mask, 'Normalized_Close'] = \
                (df_normalized.loc[mask, 'Close'] / base_price - 1) * 100
        
        logger.info("Prices normalized")
        return df_normalized
    
    def add_market_cap_rank(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add market cap ranking based on average volume"""
        df_ranked = df.copy()
        
        avg_volume = df_ranked.groupby('Crypto')['Volume'].mean().sort_values(ascending=False)
        rank_map = {crypto: rank + 1 for rank, crypto in enumerate(avg_volume.index)}
        
        df_ranked['Market_Rank'] = df_ranked['Crypto'].map(rank_map)
        
        logger.info("Market cap ranking added")
        return df_ranked

