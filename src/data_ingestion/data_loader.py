# src/data_ingestion/data_loader.py
"""
Cryptocurrency Data Loader - Flexible Version
Handles CSV files with or without 'Adj Close' column
"""

import pandas as pd
from pathlib import Path
from typing import List, Optional, Dict
from loguru import logger
from datetime import datetime
import glob
import warnings

warnings.filterwarnings('ignore', category=pd.errors.DtypeWarning)


class CryptoDataLoader:
    """Load and validate cryptocurrency data from CSV files"""
    
    def __init__(self, data_path: str = "./data/raw"):
        """
        Initialize CryptoDataLoader
        
        Args:
            data_path: Path to directory containing CSV files
        """
        self.data_path = Path(data_path)
        
        # Required columns (minimum set)
        self.required_columns = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
        
        # Optional columns
        self.optional_columns = ['Adj Close']
        
        # Create directory if it doesn't exist
        self.data_path.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"CryptoDataLoader initialized with path: {self.data_path}")
    
    def load_single_crypto(self, filename: str) -> Optional[pd.DataFrame]:
        """
        Load a single cryptocurrency CSV file
        
        Args:
            filename: Name of CSV file to load
            
        Returns:
            DataFrame with cryptocurrency data or None if error
        """
        try:
            filepath = self.data_path / filename
            
            if not filepath.exists():
                logger.error(f"File not found: {filepath}")
                return None
            
            # Load data with dtype specification to avoid warnings
            logger.info(f"Loading {filename}...")
            df = pd.read_csv(filepath, skiprows=[1], low_memory=False)
            
            # Check if this looks like crypto data
            if not self._is_crypto_data(df):
                logger.error(f"File {filename} doesn't appear to be cryptocurrency data (wrong columns)")
                return None
            
            # Validate required columns
            missing_cols = set(self.required_columns) - set(df.columns)
            if missing_cols:
                logger.error(f"Missing required columns in {filename}: {missing_cols}")
                return None
            
            # Add Adj Close if missing (use Close as substitute)
            if 'Adj Close' not in df.columns:
                logger.info(f"  'Adj Close' not found in {filename}, using 'Close' as substitute")
                df['Adj Close'] = df['Close']
            
            # Parse dates
            try:
                df['Date'] = pd.to_datetime(df['Date'])
            except Exception as e:
                logger.error(f"Error parsing dates in {filename}: {str(e)}")
                return None
            
            # Sort by date
            df = df.sort_values('Date').reset_index(drop=True)
            
            # Extract crypto name from filename
            crypto_name = filepath.stem.replace('_', ' ').title()
            df['Crypto'] = crypto_name
            
            # Select only the columns we need
            columns_to_keep = self.required_columns + self.optional_columns + ['Crypto']
            df = df[columns_to_keep]
            
            logger.info(f"✓ Loaded {filename}: {len(df)} records from {df['Date'].min().date()} to {df['Date'].max().date()}")
            
            return df
            
        except Exception as e:
            logger.error(f"Error loading {filename}: {str(e)}")
            return None
    
    def _is_crypto_data(self, df: pd.DataFrame) -> bool:
        """
        Check if DataFrame appears to be cryptocurrency data
        
        Args:
            df: DataFrame to check
            
        Returns:
            True if it looks like crypto data
        """
        # Must have at least Date, Open, High, Low, Close, Volume
        required = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
        has_required = all(col in df.columns for col in required)
        
        # Check column names - shouldn't have fashion/clothing related columns
        crypto_indicators = any(word in str(df.columns).lower() 
                               for word in ['price', 'volume', 'open', 'high', 'low', 'close'])
        
        fashion_indicators = any(word in str(df.columns).lower() 
                                for word in ['category', 'product', 'brand', 'size', 'color'])
        
        return has_required and crypto_indicators and not fashion_indicators
    
    def load_all_cryptos(self) -> pd.DataFrame:
        """
        Load all cryptocurrency CSV files and combine into single DataFrame
        
        Returns:
            Combined DataFrame with all cryptocurrency data
        """
        csv_files = list(self.data_path.glob("*.csv"))
        
        if not csv_files:
            logger.error(f"No CSV files found in {self.data_path}")
            logger.info("Please place your cryptocurrency CSV files in this directory")
            return pd.DataFrame()
        
        logger.info(f"Found {len(csv_files)} CSV files")
        
        all_data = []
        successful_loads = 0
        skipped_files = []
        
        for csv_file in csv_files:
            df = self.load_single_crypto(csv_file.name)
            if df is not None:
                all_data.append(df)
                successful_loads += 1
            else:
                skipped_files.append(csv_file.name)
        
        if not all_data:
            logger.error("No data loaded successfully")
            if skipped_files:
                logger.error(f"\nSkipped files ({len(skipped_files)}):")
                for f in skipped_files[:10]:
                    logger.error(f"  - {f}")
                if len(skipped_files) > 10:
                    logger.error(f"  ... and {len(skipped_files) - 10} more")
            return pd.DataFrame()
        
        # Combine all data
        combined_df = pd.concat(all_data, ignore_index=True)
        
        logger.info(f"\n{'='*60}")
        logger.info(f"Data Loading Summary:")
        logger.info(f"  Files found: {len(csv_files)}")
        logger.info(f"  Files loaded: {successful_loads}")
        logger.info(f"  Files skipped: {len(skipped_files)}")
        logger.info(f"  Total records: {len(combined_df):,}")
        logger.info(f"  Cryptocurrencies: {combined_df['Crypto'].nunique()}")
        logger.info(f"  Date range: {combined_df['Date'].min().date()} to {combined_df['Date'].max().date()}")
        logger.info(f"{'='*60}\n")
        
        if skipped_files and len(skipped_files) < 10:
            logger.warning(f"Skipped files: {', '.join(skipped_files)}")
        
        return combined_df
    
    def load_specific_cryptos(self, crypto_list: List[str]) -> pd.DataFrame:
        """
        Load specific cryptocurrencies
        
        Args:
            crypto_list: List of cryptocurrency names to load
            
        Returns:
            DataFrame with specified cryptocurrencies
        """
        all_data = []
        
        for crypto in crypto_list:
            # Try different filename formats
            possible_filenames = [
                f"{crypto.lower()}.csv",
                f"{crypto.lower().replace(' ', '_')}.csv",
                f"{crypto.lower().replace(' ', '-')}.csv",
            ]
            
            loaded = False
            for filename in possible_filenames:
                df = self.load_single_crypto(filename)
                if df is not None:
                    all_data.append(df)
                    loaded = True
                    break
            
            if not loaded:
                logger.warning(f"Could not load data for {crypto}")
        
        if not all_data:
            logger.error("No cryptocurrencies loaded")
            return pd.DataFrame()
        
        combined_df = pd.concat(all_data, ignore_index=True)
        logger.info(f"Loaded {len(all_data)} cryptocurrencies with {len(combined_df)} total records")
        
        return combined_df
    
    def get_data_summary(self, df: pd.DataFrame) -> Dict:
        """
        Get summary statistics for loaded data
        
        Args:
            df: DataFrame with cryptocurrency data
            
        Returns:
            Dictionary with summary statistics
        """
        if df.empty:
            logger.warning("Cannot generate summary for empty DataFrame")
            return {}
        
        try:
            min_date = df['Date'].min()
            max_date = df['Date'].max()
            
            date_range = {
                'start': str(min_date.date()) if pd.notna(min_date) else None,
                'end': str(max_date.date()) if pd.notna(max_date) else None,
                'days': (max_date - min_date).days if pd.notna(min_date) and pd.notna(max_date) else None
            }
            
            summary = {
                'total_records': len(df),
                'cryptocurrencies': df['Crypto'].nunique(),
                'crypto_list': sorted(df['Crypto'].unique().tolist()),
                'date_range': date_range,
                'missing_values': df.isnull().sum().to_dict(),
                'price_stats': {
                    'min_close': float(pd.to_numeric(df['Close'], errors='coerce').min()),
                    'max_close': float(pd.to_numeric(df['Close'], errors='coerce').max()),
                    'avg_close': float(pd.to_numeric(df['Close'], errors='coerce').mean()),
                    'median_close': float(pd.to_numeric(df['Close'], errors='coerce').median())
                },
                'volume_stats': {
                    'min': float(pd.to_numeric(df['Volume'], errors='coerce').min()),
                    'max': float(pd.to_numeric(df['Volume'], errors='coerce').max()),
                    'avg': float(pd.to_numeric(df['Volume'], errors='coerce').mean()),
                    'median': float(pd.to_numeric(df['Volume'], errors='coerce').median())
                }
            }
            
            # Per-crypto statistics
            crypto_stats = {}
            for crypto in df['Crypto'].unique():
                crypto_data = df[df['Crypto'] == crypto]
                crypto_stats[crypto] = {
                    'records': len(crypto_data),
                    'date_range': {
                        'start': str(crypto_data['Date'].min().date()),
                        'end': str(crypto_data['Date'].max().date())
                    },
                    'price_range': {
                        'min': float(crypto_data['Close'].min()),
                        'max': float(crypto_data['Close'].max()),
                        'current': float(crypto_data['Close'].iloc[-1])
                    }
                }
            
            summary['per_crypto_stats'] = crypto_stats
            
            return summary
            
        except Exception as e:
            logger.error(f"Error generating summary: {str(e)}")
            return {}
    
    def get_available_cryptos(self) -> List[str]:
        """
        Get list of available cryptocurrencies in data directory
        
        Returns:
            List of cryptocurrency names
        """
        csv_files = list(self.data_path.glob("*.csv"))
        
        cryptos = []
        for csv_file in csv_files:
            crypto_name = csv_file.stem.replace('_', ' ').title()
            cryptos.append(crypto_name)
        
        return sorted(cryptos)
    
    def validate_data_quality(self, df: pd.DataFrame) -> Dict:
        """
        Validate data quality and return issues
        
        Args:
            df: DataFrame to validate
            
        Returns:
            Dictionary with validation results
        """
        issues = []
        warnings = []
        
        if df.empty:
            issues.append("DataFrame is empty")
            return {'valid': False, 'issues': issues, 'warnings': warnings}
        
        # Check for missing required columns
        missing_cols = set(self.required_columns) - set(df.columns)
        if missing_cols:
            issues.append(f"Missing columns: {missing_cols}")
        
        # Check for missing values
        missing_pct = (df.isnull().sum() / len(df)) * 100
        high_missing = missing_pct[missing_pct > 5]
        if len(high_missing) > 0:
            warnings.append(f"High missing values (>5%): {high_missing.to_dict()}")
        
        # Check for negative prices
        price_cols = ['Open', 'High', 'Low', 'Close', 'Adj Close']
        for col in price_cols:
            if col in df.columns:
                if (df[col] < 0).any():
                    issues.append(f"Negative values found in {col}")
        
        # Check for zero volume
        if 'Volume' in df.columns:
            zero_volume_pct = (df['Volume'] == 0).sum() / len(df) * 100
            if zero_volume_pct > 10:
                warnings.append(f"High percentage of zero volume: {zero_volume_pct:.2f}%")
        
        # Check date continuity
        if 'Date' in df.columns and 'Crypto' in df.columns:
            for crypto in df['Crypto'].unique():
                crypto_data = df[df['Crypto'] == crypto].sort_values('Date')
                date_diff = crypto_data['Date'].diff()
                gaps = date_diff[date_diff > pd.Timedelta(days=2)]
                if len(gaps) > 0:
                    warnings.append(f"{crypto}: {len(gaps)} date gaps found")
        
        is_valid = len(issues) == 0
        
        return {
            'valid': is_valid,
            'issues': issues,
            'warnings': warnings,
            'total_records': len(df),
            'cryptocurrencies': df['Crypto'].nunique() if 'Crypto' in df.columns else 0
        }
    
    def export_summary_report(self, df: pd.DataFrame, output_path: str = "./reports/data_summary.txt"):
        """
        Export data summary to text file
        
        Args:
            df: DataFrame to summarize
            output_path: Path to output file
        """
        try:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            summary = self.get_data_summary(df)
            
            with open(output_path, 'w') as f:
                f.write("="*60 + "\n")
                f.write("CRYPTOCURRENCY DATA SUMMARY REPORT\n")
                f.write("="*60 + "\n\n")
                f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
                
                f.write(f"Total Records: {summary['total_records']:,}\n")
                f.write(f"Cryptocurrencies: {summary['cryptocurrencies']}\n")
                f.write(f"Date Range: {summary['date_range']['start']} to {summary['date_range']['end']}\n")
                f.write(f"Duration: {summary['date_range']['days']} days\n\n")
                
                f.write("Price Statistics:\n")
                f.write(f"  Min Close: ${summary['price_stats']['min_close']:,.2f}\n")
                f.write(f"  Max Close: ${summary['price_stats']['max_close']:,.2f}\n")
                f.write(f"  Avg Close: ${summary['price_stats']['avg_close']:,.2f}\n\n")
                
                f.write("Volume Statistics:\n")
                f.write(f"  Min: {summary['volume_stats']['min']:,.0f}\n")
                f.write(f"  Max: {summary['volume_stats']['max']:,.0f}\n")
                f.write(f"  Avg: {summary['volume_stats']['avg']:,.0f}\n\n")
                
                f.write("Cryptocurrencies:\n")
                for crypto in summary['crypto_list']:
                    f.write(f"  - {crypto}\n")
                
                f.write("\n" + "="*60 + "\n")
            
            logger.info(f"Summary report exported to {output_path}")
            
        except Exception as e:
            logger.error(f"Error exporting summary report: {str(e)}")


# Example usage
if __name__ == "__main__":
    # Setup logging
    logger.remove()
    logger.add(
        lambda msg: print(msg, end=""),
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
        level="INFO"
    )
    
    # Initialize loader
    loader = CryptoDataLoader("./data/raw")
    
    # Load all cryptocurrencies
    df = loader.load_all_cryptos()
    
    if not df.empty:
        # Get summary
        summary = loader.get_data_summary(df)
        
        # Validate data quality
        validation = loader.validate_data_quality(df)
        
        logger.info(f"\nData Quality: {'✓ Valid' if validation['valid'] else '✗ Invalid'}")
        
        if validation['issues']:
            logger.warning("Issues found:")
            for issue in validation['issues']:
                logger.warning(f"  - {issue}")
        
        if validation['warnings']:
            logger.info("Warnings:")
            for warning in validation['warnings']:
                logger.info(f"  - {warning}")
        
        # Export summary
        loader.export_summary_report(df)
    else:
        logger.error("No data loaded. Please add CSV files to ./data/raw/")