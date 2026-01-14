
# scripts/run_pipeline.py
"""
Main Data Engineering Pipeline
Orchestrates the complete end-to-end workflow
"""

import sys
from pathlib import Path
import pandas as pd
from loguru import logger

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import config
from config.logging_config import LogConfig
from src.data_ingestion.data_loader import CryptoDataLoader
from src.data_ingestion.data_validator import DataValidator
from src.data_processing.cleaner import DataCleaner
from src.data_processing.feature_engineering import FeatureEngineer
from src.analytics.eda import CryptoEDA
from src.analytics.time_series_analysis import TimeSeriesAnalyzer
from src.analytics.correlation_analysis import CorrelationAnalyzer
from src.ml_models.price_predictor import CryptoPricePredictor
from src.ml_models.model_evaluator import ModelEvaluator
from src.mcp_integration.mcp_server import MCPServer
from src.mcp_integration.agentic_analytics import AgenticAnalytics

class CryptoDataPipeline:
    """End-to-end cryptocurrency data engineering pipeline"""
    
    def __init__(self):
        # Setup logging
        log_config = LogConfig(
            log_level=config.get('logging.level', 'INFO'),
            log_file=config.get('logging.file')
        )
        self.logger = log_config.setup_logging()
        
        # Initialize components
        self.data_loader = CryptoDataLoader(config.get('data.raw_path'))
        self.validator = DataValidator()
        self.cleaner = DataCleaner(config.get('processing.handle_missing'))
        self.feature_engineer = FeatureEngineer()
        self.eda = CryptoEDA()
        self.ts_analyzer = TimeSeriesAnalyzer()
        self.corr_analyzer = CorrelationAnalyzer()
        self.ml_predictor = CryptoPricePredictor(config.get('data.models_path'))
        self.model_evaluator = ModelEvaluator()
        
        # MCP Integration
        self.mcp_server = MCPServer(self.data_loader, self.ts_analyzer)
        self.agentic_analytics = AgenticAnalytics(self.mcp_server)
        
        self.logger.info("Pipeline initialized successfully")
    
    def run_data_ingestion(self) -> pd.DataFrame:
        """Step 1: Data Ingestion"""
        self.logger.info("\n" + "="*70)
        self.logger.info("STEP 1: DATA INGESTION")
        self.logger.info("="*70)
        
        # Load all cryptocurrency data
        df = self.data_loader.load_all_cryptos()
        
        if df.empty:
            self.logger.error("No data loaded. Pipeline terminated.")
            sys.exit(1)
        
        # Get data summary
        summary = self.data_loader.get_data_summary(df)
        self.logger.info(f"\nData Summary:")
        self.logger.info(f"  Total Records: {summary['total_records']}")
        self.logger.info(f"  Cryptocurrencies: {summary['cryptocurrencies']}")
        self.logger.info(f"  Date Range: {summary['date_range']['start']} to {summary['date_range']['end']}")
        
        return df
    
    def run_data_validation(self, df: pd.DataFrame) -> bool:
        """Step 2: Data Validation"""
        self.logger.info("\n" + "="*70)
        self.logger.info("STEP 2: DATA VALIDATION")
        self.logger.info("="*70)
        
        validation_results = self.validator.validate_all(df)
        
        if not validation_results['is_valid']:
            self.logger.warning("Data validation issues found. Proceeding with caution...")
        
        return validation_results['is_valid']
    
    def run_data_cleaning(self, df: pd.DataFrame) -> pd.DataFrame:
        """Step 3: Data Cleaning"""
        self.logger.info("\n" + "="*70)
        self.logger.info("STEP 3: DATA CLEANING")
        self.logger.info("="*70)
        
        df_clean = self.cleaner.clean_pipeline(
            df, 
            remove_outliers=config.get('processing.outlier_detection', True)
        )
        
        # Save cleaned data
        output_path = Path(config.get('data.processed_path')) / 'cleaned_data.csv'
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df_clean.to_csv(output_path, index=False)
        self.logger.info(f"Cleaned data saved to: {output_path}")
        
        return df_clean
    
    def run_feature_engineering(self, df: pd.DataFrame) -> pd.DataFrame:
        """Step 4: Feature Engineering"""
        self.logger.info("\n" + "="*70)
        self.logger.info("STEP 4: FEATURE ENGINEERING")
        self.logger.info("="*70)
        
        df_features = self.feature_engineer.engineer_all_features(df)
        
        # Save feature-engineered data
        output_path = Path(config.get('data.features_path')) / 'features_data.csv'
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df_features.to_csv(output_path, index=False)
        self.logger.info(f"Feature-engineered data saved to: {output_path}")
        
        return df_features
    
    def run_eda(self, df: pd.DataFrame):
        """Step 5: Exploratory Data Analysis"""
        self.logger.info("\n" + "="*70)
        self.logger.info("STEP 5: EXPLORATORY DATA ANALYSIS")
        self.logger.info("="*70)
        
        self.eda.generate_report(df)
        
        # Time series analysis for top cryptos
        top_cryptos = df['Crypto'].value_counts().head(3).index.tolist()
        
        for crypto in top_cryptos:
            self.logger.info(f"\nAnalyzing time series for {crypto}...")
            self.ts_analyzer.stationarity_test(
                df[df['Crypto'] == crypto]['Close'], 
                name=crypto
            )
            self.ts_analyzer.decompose_series(df, crypto)
            self.ts_analyzer.analyze_autocorrelation(df, crypto)
        
        # Correlation analysis
        self.logger.info("\nPerforming correlation analysis...")
        corr_matrix = self.corr_analyzer.compute_price_correlation(df)
        self.corr_analyzer.plot_correlation_heatmap(corr_matrix)
        high_corr = self.corr_analyzer.find_highly_correlated_pairs(corr_matrix)
        
        if not high_corr.empty:
            self.logger.info("\nHighly correlated pairs:")
            self.logger.info(f"\n{high_corr.head(10)}")
    
    def run_ml_training(self, df: pd.DataFrame, cryptos: list = None):
        """Step 6: Machine Learning Model Training"""
        self.logger.info("\n" + "="*70)
        self.logger.info("STEP 6: MACHINE LEARNING MODEL TRAINING")
        self.logger.info("="*70)
        
        if cryptos is None:
            # Train on top 5 cryptocurrencies
            cryptos = df['Crypto'].value_counts().head(5).index.tolist()
        
        all_results = {}
        
        for crypto in cryptos:
            results = self.ml_predictor.train_all_models(df, crypto)
            all_results[crypto] = results
            
            # Compare models
            comparison = self.model_evaluator.compare_models(results, crypto)
            self.logger.info(f"\n{crypto} Model Comparison:")
            self.logger.info(f"\n{comparison}")
        
        return all_results
    
    def run_mcp_demo(self):
        """Step 7: MCP Server & Agentic Analytics Demo"""
        self.logger.info("\n" + "="*70)
        self.logger.info("STEP 7: MCP SERVER & AGENTIC ANALYTICS")
        self.logger.info("="*70)
        
        # Demo MCP tools
        self.logger.info("\nTesting MCP Tools...")
        
        # Test get_crypto_summary
        result = self.mcp_server.handle_request(
            "get_crypto_summary",
            {"crypto_name": "bitcoin"}
        )
        self.logger.info(f"\nBitcoin Summary: {result['result']}")
        
        # Test analyze_price_trend
        result = self.mcp_server.handle_request(
            "analyze_price_trend",
            {"crypto_name": "ethereum", "period": 30}
        )
        self.logger.info(f"\nEthereum Trend Analysis: {result['result']}")
        
        # Test compare_cryptos
        result = self.mcp_server.handle_request(
            "compare_cryptos",
            {"crypto_list": ["bitcoin", "ethereum", "solana"], "metric": "returns"}
        )
        self.logger.info(f"\nCrypto Comparison: {result['result']}")
        
        # Demo Agentic Analytics
        if self.agentic_analytics.enabled:
            self.logger.info("\nGenerating AI Insights...")
            insights = self.agentic_analytics.generate_insights("bitcoin")
            self.logger.info(f"\nAI Insights for Bitcoin: {insights}")
        else:
            self.logger.info("\nAgentic Analytics disabled (set ANTHROPIC_API_KEY to enable)")
    
    def run_complete_pipeline(self):
        """Execute the complete pipeline"""
        try:
            self.logger.info("\n" + "🚀 " + "="*66 + " 🚀")
            self.logger.info("CRYPTOCURRENCY DATA ENGINEERING PIPELINE")
            self.logger.info("="*70 + "\n")
            
            # Step 1: Data Ingestion
            df_raw = self.run_data_ingestion()
            
            # Step 2: Data Validation
            self.run_data_validation(df_raw)
            
            # Step 3: Data Cleaning
            df_clean = self.run_data_cleaning(df_raw)
            
            # Step 4: Feature Engineering
            df_features = self.run_feature_engineering(df_clean)
            
            # Step 5: EDA
            self.run_eda(df_features)
            
            # Step 6: ML Training
            ml_results = self.run_ml_training(df_features)
            
            # Step 7: MCP & Agentic Analytics
            self.run_mcp_demo()
            
            self.logger.info("\n" + "="*70)
            self.logger.info("✅ PIPELINE COMPLETED SUCCESSFULLY!")
            self.logger.info("="*70)
            
            return {
                'raw_data': df_raw,
                'clean_data': df_clean,
                'features': df_features,
                'ml_results': ml_results
            }
            
        except Exception as e:
            self.logger.error(f"\n❌ Pipeline failed with error: {str(e)}")
            raise


def main():
    """Main execution function"""
    pipeline = CryptoDataPipeline()
    results = pipeline.run_complete_pipeline()
    return results


if __name__ == "__main__":
    main()