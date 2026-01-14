
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Simple logging setup
from loguru import logger
logger.remove()
logger.add(
    sys.stdout,
    format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
    level="INFO"
)

def main():
    """Run simplified pipeline"""
    
    logger.info("="*70)
    logger.info("CRYPTOCURRENCY DATA PIPELINE - SIMPLE VERSION")
    logger.info("="*70)
    
    try:
        # Step 1: Import modules
        logger.info("\n📦 Step 1: Importing modules...")
        from src.data_ingestion.data_loader import CryptoDataLoader
        from src.data_ingestion.data_validator import DataValidator
        logger.info("✓ Modules imported successfully")
        
        # Step 2: Load data
        logger.info("\n📊 Step 2: Loading data...")
        loader = CryptoDataLoader("./data/raw")
        df = loader.load_all_cryptos()
        
        if df.empty:
            logger.error("❌ No data loaded!")
            logger.info("\nTo fix this:")
            logger.info("  1. Place your cryptocurrency CSV files in ./data/raw/")
            logger.info("  2. Or run: python scripts/create_sample_data.py")
            return 1
        
        logger.info(f"✓ Loaded {len(df):,} records")
        
        # Step 3: Validate data
        logger.info("\n✓ Step 3: Validating data...")
        validator = DataValidator()
        validation_results = validator.validate_all(df)
        
        if validation_results['is_valid']:
            logger.info("✓ Data validation passed")
        else:
            logger.warning("⚠ Some validation issues found (non-critical)")
        
        # Step 4: Get summary
        logger.info("\n📈 Step 4: Generating summary...")
        summary = loader.get_data_summary(df)
        
        logger.info(f"\nDataset Summary:")
        logger.info(f"  Total Records: {summary['total_records']:,}")
        logger.info(f"  Cryptocurrencies: {summary['cryptocurrencies']}")
        logger.info(f"  Date Range: {summary['date_range']['start']} to {summary['date_range']['end']}")
        logger.info(f"  Duration: {summary['date_range']['days']} days")
        
        logger.info(f"\nPrice Statistics:")
        logger.info(f"  Min: ${summary['price_stats']['min_close']:,.2f}")
        logger.info(f"  Max: ${summary['price_stats']['max_close']:,.2f}")
        logger.info(f"  Avg: ${summary['price_stats']['avg_close']:,.2f}")
        
        logger.info(f"\nCryptocurrencies:")
        for crypto in summary['crypto_list'][:10]:
            logger.info(f"  - {crypto}")
        
        if len(summary['crypto_list']) > 10:
            logger.info(f"  ... and {len(summary['crypto_list']) - 10} more")
        
        # Step 5: Save processed data
        logger.info("\n💾 Step 5: Saving data...")
        output_path = Path("./data/processed/cleaned_data.csv")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        logger.info(f"✓ Data saved to: {output_path}")
        
        # Success!
        logger.info("\n" + "="*70)
        logger.info("✅ PIPELINE COMPLETED SUCCESSFULLY!")
        logger.info("="*70)
        
        logger.info("\nNext steps:")
        logger.info("  1. Run feature engineering: python scripts/cli.py engineer -i data/processed/cleaned_data.csv -o data/features/features_data.csv")
        logger.info("  2. Train models: python scripts/cli.py train -d data/features/features_data.csv -c bitcoin")
        logger.info("  3. Or run full pipeline: python scripts/run_pipeline.py")
        
        return 0
        
    except ImportError as e:
        logger.error(f"\n❌ Import Error: {str(e)}")
        logger.info("\nPossible fixes:")
        logger.info("  1. Make sure you're running from the project root directory")
        logger.info("  2. Check that all source files exist in src/")
        logger.info("  3. Verify imports with: python -c 'from src.data_ingestion.data_loader import CryptoDataLoader'")
        return 1
        
    except Exception as e:
        logger.error(f"\n❌ Error: {str(e)}")
        logger.exception("Full error details:")
        return 1


if __name__ == "__main__":
    sys.exit(main())