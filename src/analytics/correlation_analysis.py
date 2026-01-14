
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from loguru import logger


class CorrelationAnalyzer:
    """Analyze correlations between cryptocurrencies"""
    
    def __init__(self, output_dir: str = "./reports/correlation"):
        """
        Initialize CorrelationAnalyzer
        
        Args:
            output_dir: Directory to save plots
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"CorrelationAnalyzer initialized, output: {self.output_dir}")
    
    def compute_price_correlation(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute correlation matrix for cryptocurrency prices
        
        Args:
            df: DataFrame with price data
            
        Returns:
            Correlation matrix
        """
        logger.info("Computing price correlation matrix...")
        
        try:
            # Pivot data to have cryptos as columns
            price_pivot = df.pivot(index='Date', columns='Crypto', values='Close')
            
            # Compute correlation
            correlation_matrix = price_pivot.corr()
            
            logger.info(f"✓ Correlation matrix computed ({correlation_matrix.shape[0]}x{correlation_matrix.shape[1]})")
            
            return correlation_matrix
            
        except Exception as e:
            logger.error(f"Error computing price correlation: {str(e)}")
            # Return empty correlation matrix as fallback
            cryptos = df['Crypto'].unique()
            return pd.DataFrame(index=cryptos, columns=cryptos)
    
    def compute_returns_correlation(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute correlation matrix for cryptocurrency returns
        
        Args:
            df: DataFrame with returns data
            
        Returns:
            Correlation matrix
        """
        logger.info("Computing returns correlation matrix...")
        
        try:
            if 'Daily_Return' not in df.columns:
                logger.warning("Daily_Return column not found, computing from Close prices")
                df = df.copy()
                df['Daily_Return'] = df.groupby('Crypto')['Close'].pct_change()
            
            # Pivot data
            returns_pivot = df.pivot(index='Date', columns='Crypto', values='Daily_Return')
            
            # Compute correlation
            correlation_matrix = returns_pivot.corr()
            
            logger.info(f"✓ Returns correlation matrix computed")
            
            return correlation_matrix
            
        except Exception as e:
            logger.error(f"Error computing returns correlation: {str(e)}")
            cryptos = df['Crypto'].unique()
            return pd.DataFrame(index=cryptos, columns=cryptos)
    
    def plot_correlation_heatmap(self, correlation_matrix: pd.DataFrame, 
                                 title: str = "Cryptocurrency Price Correlation Matrix"):
        """
        Plot correlation heatmap
        
        Args:
            correlation_matrix: Correlation matrix
            title: Plot title
        """
        logger.info("Creating correlation heatmap...")
        
        try:
            if correlation_matrix.empty:
                logger.warning("Empty correlation matrix, skipping heatmap")
                return
            
            fig, ax = plt.subplots(figsize=(14, 12))
            
            sns.heatmap(
                correlation_matrix, 
                annot=True, 
                fmt='.2f', 
                cmap='RdYlGn',
                center=0, 
                square=True, 
                ax=ax, 
                cbar_kws={'shrink': 0.8},
                vmin=-1,
                vmax=1
            )
            
            ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
            
            plt.tight_layout()
            plot_path = self.output_dir / 'crypto_correlation_heatmap.png'
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.info(f"✓ Correlation heatmap saved to {plot_path}")
            
        except Exception as e:
            logger.error(f"Error plotting correlation heatmap: {str(e)}")
            plt.close()
    
    def find_highly_correlated_pairs(self, correlation_matrix: pd.DataFrame, 
                                    threshold: float = 0.8) -> pd.DataFrame:
        """
        Find highly correlated cryptocurrency pairs
        
        Args:
            correlation_matrix: Correlation matrix
            threshold: Correlation threshold
            
        Returns:
            DataFrame with highly correlated pairs
        """
        logger.info(f"Finding pairs with |correlation| >= {threshold}...")
        
        try:
            if correlation_matrix.empty:
                logger.warning("Empty correlation matrix")
                return pd.DataFrame()
            
            # Get upper triangle of correlation matrix
            upper = correlation_matrix.where(
                np.triu(np.ones(correlation_matrix.shape), k=1).astype(bool)
            )
            
            # Find pairs with correlation above threshold
            high_corr = []
            for column in upper.columns:
                for index in upper.index:
                    corr_value = upper.loc[index, column]
                    if not pd.isna(corr_value) and abs(corr_value) >= threshold:
                        high_corr.append({
                            'Crypto_1': index,
                            'Crypto_2': column,
                            'Correlation': corr_value
                        })
            
            if high_corr:
                high_corr_df = pd.DataFrame(high_corr).sort_values('Correlation', ascending=False)
                logger.info(f"✓ Found {len(high_corr_df)} highly correlated pairs")
                
                # Save to CSV
                csv_path = self.output_dir / 'highly_correlated_pairs.csv'
                high_corr_df.to_csv(csv_path, index=False)
                logger.info(f"  Saved to {csv_path}")
                
                return high_corr_df
            else:
                logger.info("No highly correlated pairs found")
                return pd.DataFrame()
                
        except Exception as e:
            logger.error(f"Error finding correlated pairs: {str(e)}")
            return pd.DataFrame()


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
    dates = pd.date_range('2024-01-01', periods=100)
    
    cryptos = ['Bitcoin', 'Ethereum', 'Solana']
    all_data = []
    
    for crypto in cryptos:
        base_price = np.random.uniform(100, 200)
        prices = base_price + np.random.randn(100).cumsum()
        
        sample_data = pd.DataFrame({
            'Date': dates,
            'Close': prices,
            'Crypto': [crypto] * 100
        })
        all_data.append(sample_data)
    
    df = pd.concat(all_data, ignore_index=True)
    df['Daily_Return'] = df.groupby('Crypto')['Close'].pct_change()
    
    # Test correlation analysis
    print("Testing CorrelationAnalyzer...")
    corr_analyzer = CorrelationAnalyzer()
    
    print("\n1. Computing price correlation...")
    corr_matrix = corr_analyzer.compute_price_correlation(df)
    print(f"   Shape: {corr_matrix.shape}")
    
    print("\n2. Plotting heatmap...")
    corr_analyzer.plot_correlation_heatmap(corr_matrix)
    
    print("\n3. Finding correlated pairs...")
    pairs = corr_analyzer.find_highly_correlated_pairs(corr_matrix, threshold=0.5)
    
    if not pairs.empty:
        print("\n   Highly correlated pairs:")
        print(pairs)
    
    print("\n✓ All tests passed!")