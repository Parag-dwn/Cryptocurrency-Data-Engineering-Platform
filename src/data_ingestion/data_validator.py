# src/data_ingestion/data_validator.py
"""
Data Validator
Validates cryptocurrency data quality and integrity
"""

from typing import Tuple, List, Dict
import pandas as pd
import numpy as np
from loguru import logger


class DataValidator:
    """Validate data quality and integrity"""
    
    def __init__(self):
        """Initialize DataValidator"""
        self.validation_results = []
        logger.info("DataValidator initialized")
    
    def validate_schema(self, df: pd.DataFrame) -> Tuple[bool, List[str]]:
        """
        Validate DataFrame schema
        
        Args:
            df: DataFrame to validate
            
        Returns:
            Tuple of (is_valid, list_of_issues)
        """
        issues = []
        required_columns = ['Date', 'Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume', 'Crypto']
        
        # Check required columns
        missing_cols = set(required_columns) - set(df.columns)
        if missing_cols:
            issues.append(f"Missing columns: {missing_cols}")
        
        # Check data types
        if 'Date' in df.columns:
            if not pd.api.types.is_datetime64_any_dtype(df['Date']):
                issues.append("Date column is not datetime type")
        
        # Check numeric columns
        numeric_cols = ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']
        for col in numeric_cols:
            if col in df.columns:
                if not pd.api.types.is_numeric_dtype(df[col]):
                    issues.append(f"{col} is not numeric type")
        
        # Check crypto column
        if 'Crypto' in df.columns:
            if df['Crypto'].isnull().any():
                issues.append("Crypto column contains null values")
        
        is_valid = len(issues) == 0
        
        if is_valid:
            logger.info("✓ Schema validation passed")
        else:
            logger.warning(f"✗ Schema validation failed: {len(issues)} issues")
        
        return is_valid, issues
    
    def validate_data_quality(self, df: pd.DataFrame) -> Tuple[bool, List[str]]:
        """
        Validate data quality
        
        Args:
            df: DataFrame to validate
            
        Returns:
            Tuple of (is_valid, list_of_issues)
        """
        issues = []
        
        # Check for missing values
        missing_pct = (df.isnull().sum() / len(df)) * 100
        high_missing = missing_pct[missing_pct > 5].to_dict()
        if high_missing:
            issues.append(f"High missing values (>5%): {high_missing}")
        
        # Check for negative values in price columns
        price_cols = ['Open', 'High', 'Low', 'Close','Adj Close']

        for col in price_cols:
            if col in df.columns:
            # ensure numeric comparison
                values = pd.to_numeric(df[col], errors='coerce')
                negative_count = (values < 0).sum()

            if negative_count > 0:
                issues.append(
                    f"Negative values found in {col}: {negative_count} records"
                )

        
        # Check for zero volume
        if 'Volume' in df.columns:
            zero_volume_pct = (df['Volume'] == 0).sum() / len(df) * 100
            if zero_volume_pct > 10:
                issues.append(f"High zero volume records: {zero_volume_pct:.2f}%")
        
        # Check price consistency (High >= Low, Close between High and Low)
        if all(col in df.columns for col in ['High', 'Low', 'Close', 'Open']):
            # High should be >= Low
            invalid_high_low = df[df['High'] < df['Low']]
            if len(invalid_high_low) > 0:
                issues.append(f"High < Low in {len(invalid_high_low)} records")
            
            # Close should be between High and Low
            invalid_close = df[(df['Close'] > df['High']) | (df['Close'] < df['Low'])]
            if len(invalid_close) > 0:
                issues.append(f"Close outside High/Low range in {len(invalid_close)} records")
            
            # Open should be between High and Low
            invalid_open = df[(df['Open'] > df['High']) | (df['Open'] < df['Low'])]
            if len(invalid_open) > 0:
                issues.append(f"Open outside High/Low range in {len(invalid_open)} records")
        
        # Check for duplicate dates per crypto
        if 'Date' in df.columns and 'Crypto' in df.columns:
            duplicates = df.groupby(['Crypto', 'Date']).size()
            duplicates = duplicates[duplicates > 1]
            if len(duplicates) > 0:
                
                
                issues.append(f"Duplicate date-crypto pairs: {len(duplicates)}")
        
        # Check for outliers in prices (extreme values)
        if 'Close' in df.columns and 'Crypto' in df.columns:
            for crypto in df['Crypto'].unique():
                crypto_data = pd.to_numeric(df[df['Crypto'] == crypto]['Close'], errors='coerce').dropna()
                
                if len(crypto_data) > 0:
                    Q1 = crypto_data.quantile(0.25)
                    Q3 = crypto_data.quantile(0.75)
                    IQR = Q3 - Q1
                    
                    lower_bound = Q1 - 3 * IQR
                    upper_bound = Q3 + 3 * IQR
                    
                    outliers = crypto_data[(crypto_data < lower_bound) | (crypto_data > upper_bound)]
                    
                    if len(outliers) > len(crypto_data) * 0.05:  # More than 5% outliers
                        issues.append(f"{crypto}: High number of outliers ({len(outliers)} / {len(crypto_data)})")
        
        is_valid = len(issues) == 0
        
        if is_valid:
            logger.info("✓ Data quality validation passed")
        else:
            logger.warning(f"✗ Data quality validation failed: {len(issues)} issues")
        
        return is_valid, issues
    
    def validate_completeness(self, df: pd.DataFrame) -> Tuple[bool, List[str]]:
        """
        Validate data completeness
        
        Args:
            df: DataFrame to validate
            
        Returns:
            Tuple of (is_valid, list_of_issues)
        """
        issues = []
        
        if df.empty:
            issues.append("DataFrame is empty")
            return False, issues
        
        # Check minimum number of records
        min_records = 30
        if 'Crypto' in df.columns:
            for crypto in df['Crypto'].unique():
                crypto_count = len(df[df['Crypto'] == crypto])
                if crypto_count < min_records:
                    issues.append(f"{crypto}: Insufficient data ({crypto_count} records, minimum {min_records})")
        else:
            if len(df) < min_records:
                issues.append(f"Insufficient data ({len(df)} records, minimum {min_records})")
        
        # Check date continuity
        if 'Date' in df.columns and 'Crypto' in df.columns:
            for crypto in df['Crypto'].unique():
                crypto_data = df[df['Crypto'] == crypto].sort_values('Date')
                
                if len(crypto_data) > 1:
                    date_diff = crypto_data['Date'].diff()
                    
                    # Check for large gaps (more than 7 days)
                    large_gaps = date_diff[date_diff > pd.Timedelta(days=7)]
                    
                    if len(large_gaps) > 0:
                        issues.append(f"{crypto}: {len(large_gaps)} date gaps > 7 days")
        
        is_valid = len(issues) == 0
        
        if is_valid:
            logger.info("✓ Completeness validation passed")
        else:
            logger.warning(f"✗ Completeness validation failed: {len(issues)} issues")
        
        return is_valid, issues
    
    def validate_all(self, df: pd.DataFrame) -> Dict:
        """
        Run all validations
        
        Args:
            df: DataFrame to validate
            
        Returns:
            Dictionary with validation results
        """
        logger.info("Starting comprehensive data validation...")
        
        schema_valid, schema_issues = self.validate_schema(df)
        quality_valid, quality_issues = self.validate_data_quality(df)
        completeness_valid, completeness_issues = self.validate_completeness(df)
        
        results = {
            'is_valid': schema_valid and quality_valid and completeness_valid,
            'schema_validation': {
                'passed': schema_valid,
                'issues': schema_issues
            },
            'quality_validation': {
                'passed': quality_valid,
                'issues': quality_issues
            },
            'completeness_validation': {
                'passed': completeness_valid,
                'issues': completeness_issues
            },
            'total_issues': len(schema_issues) + len(quality_issues) + len(completeness_issues)
        }
        
        # Print summary
        logger.info("\n" + "="*60)
        logger.info("VALIDATION SUMMARY")
        logger.info("="*60)
        
        if results['is_valid']:
            logger.info("✓ All validations passed")
        else:
            logger.warning("✗ Validation issues found")
            
            if not schema_valid:
                logger.warning("\nSchema Issues:")
                for issue in schema_issues:
                    logger.warning(f"  - {issue}")
            
            if not quality_valid:
                logger.warning("\nQuality Issues:")
                for issue in quality_issues:
                    logger.warning(f"  - {issue}")
            
            if not completeness_valid:
                logger.warning("\nCompleteness Issues:")
                for issue in completeness_issues:
                    logger.warning(f"  - {issue}")
        
        logger.info("="*60 + "\n")
        
        return results
    
    def generate_validation_report(self, df: pd.DataFrame, output_path: str = "./reports/validation_report.txt"):
        """
        Generate detailed validation report
        
        Args:
            df: DataFrame to validate
            output_path: Path to save report
        """
        from pathlib import Path
        from datetime import datetime
        
        try:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            results = self.validate_all(df)
            
            with open(output_path, 'w') as f:
                f.write("="*60 + "\n")
                f.write("DATA VALIDATION REPORT\n")
                f.write("="*60 + "\n\n")
                f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Total Records: {len(df):,}\n\n")
                
                f.write("VALIDATION RESULTS\n")
                f.write("-"*60 + "\n\n")
                
                # Schema validation
                f.write("Schema Validation: ")
                f.write("PASSED\n" if results['schema_validation']['passed'] else "FAILED\n")
                if results['schema_validation']['issues']:
                    for issue in results['schema_validation']['issues']:
                        f.write(f"  - {issue}\n")
                f.write("\n")
                
                # Quality validation
                f.write("Quality Validation: ")
                f.write("PASSED\n" if results['quality_validation']['passed'] else "FAILED\n")
                if results['quality_validation']['issues']:
                    for issue in results['quality_validation']['issues']:
                        f.write(f"  - {issue}\n")
                f.write("\n")
                
                # Completeness validation
                f.write("Completeness Validation: ")
                f.write("PASSED\n" if results['completeness_validation']['passed'] else "FAILED\n")
                if results['completeness_validation']['issues']:
                    for issue in results['completeness_validation']['issues']:
                        f.write(f"  - {issue}\n")
                f.write("\n")
                
                f.write("="*60 + "\n")
                f.write(f"OVERALL: {'PASSED' if results['is_valid'] else 'FAILED'}\n")
                f.write(f"Total Issues: {results['total_issues']}\n")
                f.write("="*60 + "\n")
            
            logger.info(f"Validation report saved to {output_path}")
            
        except Exception as e:
            logger.error(f"Error generating validation report: {str(e)}")


# Example usage
if __name__ == "__main__":
    # Setup logging
    logger.remove()
    logger.add(
        lambda msg: print(msg, end=""),
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
        level="INFO"
    )
    
    # Create sample data
    import numpy as np
    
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
    
    # Validate
    validator = DataValidator()
    results = validator.validate_all(sample_data)
    
    # Generate report
    validator.generate_validation_report(sample_data)