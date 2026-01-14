
import pandas as pd
import numpy as np
from loguru import logger
from typing import Optional


class DataCleaner:
    """Clean and prepare cryptocurrency data"""
    
    def __init__(self, handle_missing: str = "forward_fill"):
        """
        Initialize DataCleaner
        
        Args:
            handle_missing: Method to handle missing values
                          ('forward_fill', 'backward_fill', 'interpolate', 'drop')
        """
        self.handle_missing = handle_missing
        logger.info(f"DataCleaner initialized with missing value strategy: {handle_missing}")
    
    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing values in dataset
        
        Args:
            df: DataFrame with potential missing values
            
        Returns:
            DataFrame with missing values handled
        """
        df_clean = df.copy()
        
        # Log missing values before cleaning
        missing_before = df_clean.isnull().sum()
        total_missing = missing_before.sum()
        
        if total_missing > 0:
            logger.info(f"Found {total_missing} missing values")
            missing_cols = missing_before[missing_before > 0]
            for col, count in missing_cols.items():
                logger.info(f"  {col}: {count} missing ({count/len(df_clean)*100:.2f}%)")
        
        if self.handle_missing == "forward_fill":
            # Forward fill per crypto
            df_clean = df_clean.groupby('Crypto', group_keys=False).apply(
                lambda x: x.fillna(method='ffill').fillna(method='bfill')
            )
            
        elif self.handle_missing == "backward_fill":
            # Backward fill per crypto
            df_clean = df_clean.groupby('Crypto', group_keys=False).apply(
                lambda x: x.fillna(method='bfill').fillna(method='ffill')
            )
            
        elif self.handle_missing == "interpolate":
            # Interpolate numeric columns per crypto
            numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
            for crypto in df_clean['Crypto'].unique():
                mask = df_clean['Crypto'] == crypto
                df_clean.loc[mask, numeric_cols] = (
                    df_clean.loc[mask, numeric_cols].interpolate(method='linear', limit_direction='both')
                )
            
        elif self.handle_missing == "drop":
            # Drop rows with missing values
            df_clean = df_clean.dropna()
        
        # Log results
        missing_after = df_clean.isnull().sum().sum()
        
        if missing_after > 0:
            logger.warning(f"Remaining missing values: {missing_after}")
        else:
            logger.info("✓ All missing values handled")
        
        return df_clean
    
    def remove_outliers(self, df: pd.DataFrame, method: str = "iqr", threshold: float = 3.0) -> pd.DataFrame:
        """
        Remove outliers from price and volume data
        
        Args:
            df: DataFrame with data
            method: Outlier detection method ('iqr' or 'zscore')
            threshold: Threshold for outlier detection
            
        Returns:
            DataFrame with outliers removed
        """
        logger.info(f"Removing outliers using {method} method...")
        df_clean = df.copy()
        numeric_cols = ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']
        
        outliers_removed = 0
        
        for crypto in df_clean['Crypto'].unique():
            crypto_mask = df_clean['Crypto'] == crypto
            
            for col in numeric_cols:
                if col not in df_clean.columns:
                    continue
                
                values = df_clean.loc[crypto_mask, col]
                
                if method == "iqr":
                    Q1 = values.quantile(0.25)
                    Q3 = values.quantile(0.75)
                    IQR = Q3 - Q1
                    lower_bound = Q1 - 1.5 * IQR
                    upper_bound = Q3 + 1.5 * IQR
                    
                    outlier_mask = crypto_mask & (
                        (df_clean[col] < lower_bound) | (df_clean[col] > upper_bound)
                    )
                    
                elif method == "zscore":
                    mean = values.mean()
                    std = values.std()
                    z_scores = np.abs((values - mean) / std)
                    outlier_mask = crypto_mask & (z_scores > threshold)
                
                outliers_count = outlier_mask.sum()
                if outliers_count > 0:
                    df_clean.loc[outlier_mask, col] = np.nan
                    outliers_removed += outliers_count
        
        # Fill outliers with interpolation
        if outliers_removed > 0:
            logger.info(f"Marked {outliers_removed} outliers as NaN")
            df_clean = self.handle_missing_values(df_clean)
        else:
            logger.info("No outliers detected")
        
        return df_clean
    
    def remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Remove duplicate records
        
        Args:
            df: DataFrame with potential duplicates
            
        Returns:
            DataFrame with duplicates removed
        """
        before_count = len(df)
        df_clean = df.drop_duplicates(subset=['Date', 'Crypto'], keep='first')
        duplicates_removed = before_count - len(df_clean)
        
        if duplicates_removed > 0:
            logger.info(f"Removed {duplicates_removed} duplicate records")
        else:
            logger.info("No duplicates found")
        
        return df_clean
    
    def fix_price_inconsistencies(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fix price inconsistencies (e.g., High < Low)
        
        Args:
            df: DataFrame with price data
            
        Returns:
            DataFrame with fixed prices
        """
        logger.info("Checking for price inconsistencies...")
        df_clean = df.copy()
        fixes_made = 0
        
        # Ensure High >= Low
        invalid_mask = df_clean['High'] < df_clean['Low']
        if invalid_mask.any():
            count = invalid_mask.sum()
            logger.warning(f"Found {count} records where High < Low, swapping values")
            df_clean.loc[invalid_mask, ['High', 'Low']] = (
                df_clean.loc[invalid_mask, ['Low', 'High']].values
            )
            fixes_made += count
        
        # Ensure Close is between High and Low
        invalid_close = (df_clean['Close'] > df_clean['High']) | (df_clean['Close'] < df_clean['Low'])
        if invalid_close.any():
            count = invalid_close.sum()
            logger.warning(f"Found {count} records where Close is outside High/Low range")
            # Clip Close to be within High/Low
            df_clean.loc[invalid_close, 'Close'] = df_clean.loc[invalid_close, ['High', 'Low', 'Close']].apply(
                lambda x: np.clip(x['Close'], x['Low'], x['High']), axis=1
            )
            fixes_made += count
        
        # Ensure Open is between High and Low
        invalid_open = (df_clean['Open'] > df_clean['High']) | (df_clean['Open'] < df_clean['Low'])
        if invalid_open.any():
            count = invalid_open.sum()
            logger.warning(f"Found {count} records where Open is outside High/Low range")
            # Clip Open to be within High/Low
            df_clean.loc[invalid_open, 'Open'] = df_clean.loc[invalid_open, ['High', 'Low', 'Open']].apply(
                lambda x: np.clip(x['Open'], x['Low'], x['High']), axis=1
            )
            fixes_made += count
        
        if fixes_made == 0:
            logger.info("✓ No price inconsistencies found")
        else:
            logger.info(f"✓ Fixed {fixes_made} price inconsistencies")
        
        return df_clean
    
    def clean_pipeline(self, df: pd.DataFrame, remove_outliers: bool = True) -> pd.DataFrame:
        """
        Complete cleaning pipeline
        
        Args:
            df: Raw DataFrame
            remove_outliers: Whether to remove outliers
            
        Returns:
            Cleaned DataFrame
        """
        logger.info("\n" + "="*60)
        logger.info("Starting data cleaning pipeline...")
        logger.info("="*60)
        
        df_clean = df.copy()
        
        # Step 1: Remove duplicates
        logger.info("\nStep 1: Removing duplicates...")
        df_clean = self.remove_duplicates(df_clean)
        
        # Step 2: Fix price inconsistencies
        logger.info("\nStep 2: Fixing price inconsistencies...")
        df_clean = self.fix_price_inconsistencies(df_clean)
        
        # Step 3: Handle missing values
        logger.info("\nStep 3: Handling missing values...")
        df_clean = self.handle_missing_values(df_clean)
        
        # Step 4: Remove outliers (optional)
        if remove_outliers:
            logger.info("\nStep 4: Removing outliers...")
            df_clean = self.remove_outliers(df_clean)
        else:
            logger.info("\nStep 4: Skipping outlier removal (disabled)")
        
        logger.info("\n" + "="*60)
        logger.info("✓ Data cleaning complete!")
        logger.info(f"  Initial records: {len(df):,}")
        logger.info(f"  Final records: {len(df_clean):,}")
        logger.info(f"  Records removed: {len(df) - len(df_clean):,}")
        logger.info("="*60 + "\n")
        
        return df_clean


# Test the module
if __name__ == "__main__":
    # Setup logging
    logger.remove()
    logger.add(
        lambda msg: print(msg, end=""),
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
        level="INFO"
    )
    
    # Create sample data with issues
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
    
    # Add some issues
    sample_data.loc[10, 'Close'] = np.nan  # Missing value
    sample_data = pd.concat([sample_data, sample_data.iloc[[0]]])  # Duplicate
    
    # Clean data
    cleaner = DataCleaner(handle_missing='forward_fill')
    cleaned_data = cleaner.clean_pipeline(sample_data, remove_outliers=True)
    
    print("\nCleaned data shape:", cleaned_data.shape)