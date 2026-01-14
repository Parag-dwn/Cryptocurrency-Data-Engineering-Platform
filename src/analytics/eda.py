
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from loguru import logger
from typing import List, Optional


class CryptoEDA:
    """Exploratory Data Analysis for cryptocurrency data"""
    
    def __init__(self, output_dir: str = "./reports/eda"):
        """
        Initialize CryptoEDA
        
        Args:
            output_dir: Directory to save plots and reports
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Set plotting style
        plt.style.use('seaborn-v0_8-darkgrid')
        sns.set_palette("husl")
        
        logger.info(f"CryptoEDA initialized, output directory: {self.output_dir}")
    
    def summary_statistics(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate comprehensive summary statistics
        
        Args:
            df: DataFrame with cryptocurrency data
            
        Returns:
            DataFrame with summary statistics
        """
        logger.info("Generating summary statistics...")
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        numeric_cols = [col for col in numeric_cols if col not in ['Year', 'Month', 'Day', 'DayOfWeek', 'Quarter']]
        
        summary = df.groupby('Crypto')[numeric_cols].agg([
            'count', 'mean', 'std', 'min', 'max',
            ('q25', lambda x: x.quantile(0.25)),
            ('median', lambda x: x.quantile(0.5)),
            ('q75', lambda x: x.quantile(0.75))
        ])
        
        # Save to CSV
        summary_path = self.output_dir / 'summary_statistics.csv'
        summary.to_csv(summary_path)
        logger.info(f"✓ Summary statistics saved to {summary_path}")
        
        return summary
    
    def plot_price_history(self, df: pd.DataFrame, cryptos: Optional[List[str]] = None):
        """
        Plot price history for cryptocurrencies
        
        Args:
            df: DataFrame with price data
            cryptos: List of cryptocurrencies to plot (default: top 10)
        """
        logger.info("Creating price history plots...")
        
        if cryptos is None:
            cryptos = df['Crypto'].unique()[:10]
        
        n_cryptos = len(cryptos)
        fig, axes = plt.subplots(n_cryptos, 1, figsize=(15, 4*n_cryptos))
        
        if n_cryptos == 1:
            axes = [axes]
        
        for idx, crypto in enumerate(cryptos):
            crypto_data = df[df['Crypto'] == crypto].sort_values('Date')
            
            axes[idx].plot(crypto_data['Date'], crypto_data['Close'], 
                          label='Close Price', linewidth=1.5, color='steelblue')
            axes[idx].set_title(f'{crypto} Price History', fontsize=14, fontweight='bold')
            axes[idx].set_xlabel('Date')
            axes[idx].set_ylabel('Price (USD)')
            axes[idx].legend()
            axes[idx].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_path = self.output_dir / 'price_history.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"✓ Price history plot saved to {plot_path}")
    
    def plot_volume_analysis(self, df: pd.DataFrame, cryptos: Optional[List[str]] = None):
        """
        Analyze and plot trading volume
        
        Args:
            df: DataFrame with volume data
            cryptos: List of cryptocurrencies to analyze (default: top 10)
        """
        logger.info("Creating volume analysis plot...")
        
        if cryptos is None:
            cryptos = df['Crypto'].unique()[:10]
        
        fig, ax = plt.subplots(figsize=(14, 6))
        
        volume_summary = df[df['Crypto'].isin(cryptos)].groupby('Crypto')['Volume'].mean().sort_values(ascending=False)
        
        volume_summary.plot(kind='bar', ax=ax, color='steelblue', edgecolor='black')
        ax.set_title('Average Trading Volume by Cryptocurrency', fontsize=16, fontweight='bold')
        ax.set_xlabel('Cryptocurrency', fontsize=12)
        ax.set_ylabel('Average Volume', fontsize=12)
        ax.tick_params(axis='x', rotation=45)
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plot_path = self.output_dir / 'volume_analysis.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"✓ Volume analysis plot saved to {plot_path}")
    
    def plot_correlation_matrix(self, df: pd.DataFrame, crypto: str):
        """
        Plot correlation matrix for a specific cryptocurrency
        
        Args:
            df: DataFrame with features
            crypto: Cryptocurrency name
        """
        logger.info(f"Creating correlation matrix for {crypto}...")
        
        crypto_data = df[df['Crypto'] == crypto]
        
        # Select relevant columns
        cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        if 'Daily_Return' in crypto_data.columns:
            cols.append('Daily_Return')
        
        cols = [c for c in cols if c in crypto_data.columns]
        
        corr_matrix = crypto_data[cols].corr()
        
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                   center=0, square=True, ax=ax, cbar_kws={'shrink': 0.8})
        ax.set_title(f'{crypto} - Correlation Matrix', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plot_path = self.output_dir / f'{crypto}_correlation.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"✓ Correlation matrix saved to {plot_path}")
    
    def plot_returns_distribution(self, df: pd.DataFrame, cryptos: Optional[List[str]] = None):
        """
        Plot distribution of returns
        
        Args:
            df: DataFrame with return data
            cryptos: List of cryptocurrencies (default: top 6)
        """
        logger.info("Creating returns distribution plots...")
        
        if 'Daily_Return' not in df.columns:
            logger.warning("Daily_Return column not found, skipping returns distribution")
            return
        
        if cryptos is None:
            cryptos = df['Crypto'].unique()[:6]
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()
        
        for idx, crypto in enumerate(cryptos):
            if idx >= len(axes):
                break
            
            crypto_data = df[df['Crypto'] == crypto]
            returns = crypto_data['Daily_Return'].dropna()
            
            if len(returns) == 0:
                continue
            
            axes[idx].hist(returns, bins=50, alpha=0.7, color='steelblue', edgecolor='black')
            axes[idx].axvline(returns.mean(), color='red', linestyle='--', 
                            label=f'Mean: {returns.mean():.4f}')
            axes[idx].set_title(f'{crypto} Returns Distribution', fontweight='bold')
            axes[idx].set_xlabel('Daily Return')
            axes[idx].set_ylabel('Frequency')
            axes[idx].legend()
            axes[idx].grid(True, alpha=0.3)
        
        # Hide unused subplots
        for idx in range(len(cryptos), len(axes)):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        plot_path = self.output_dir / 'returns_distribution.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"✓ Returns distribution plot saved to {plot_path}")
    
    def plot_price_comparison(self, df: pd.DataFrame, cryptos: Optional[List[str]] = None):
        """
        Plot normalized price comparison
        
        Args:
            df: DataFrame with price data
            cryptos: List of cryptocurrencies to compare
        """
        logger.info("Creating price comparison plot...")
        
        if cryptos is None:
            cryptos = df['Crypto'].unique()[:5]
        
        fig, ax = plt.subplots(figsize=(15, 8))
        
        for crypto in cryptos:
            crypto_data = df[df['Crypto'] == crypto].sort_values('Date')
            if len(crypto_data) > 0:
                # Normalize to 100 at start
                normalized = (crypto_data['Close'] / crypto_data['Close'].iloc[0]) * 100
                ax.plot(crypto_data['Date'], normalized, label=crypto, linewidth=2)
        
        ax.set_title('Normalized Price Comparison (Base = 100)', fontsize=16, fontweight='bold')
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Normalized Price', fontsize=12)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_path = self.output_dir / 'price_comparison.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"✓ Price comparison plot saved to {plot_path}")
    
    def generate_report(self, df: pd.DataFrame):
        """
        Generate complete EDA report
        
        Args:
            df: DataFrame with cryptocurrency data
        """
        logger.info("\n" + "="*60)
        logger.info("Generating comprehensive EDA report...")
        logger.info("="*60)
        
        try:
            # Summary statistics
            logger.info("\nStep 1: Generating summary statistics...")
            summary = self.summary_statistics(df)
            
            # Price history plots
            logger.info("\nStep 2: Creating price history plots...")
            self.plot_price_history(df)
            
            # Volume analysis
            logger.info("\nStep 3: Creating volume analysis...")
            self.plot_volume_analysis(df)
            
            # Returns distribution
            logger.info("\nStep 4: Creating returns distribution...")
            self.plot_returns_distribution(df)
            
            # Price comparison
            logger.info("\nStep 5: Creating price comparison...")
            self.plot_price_comparison(df)
            
            # Per-crypto correlation matrices (top 5)
            logger.info("\nStep 6: Creating correlation matrices...")
            for crypto in df['Crypto'].unique()[:5]:
                self.plot_correlation_matrix(df, crypto)
            
            logger.info("\n" + "="*60)
            logger.info(f"✓ EDA report generated successfully!")
            logger.info(f"  Output directory: {self.output_dir}")
            logger.info(f"  Files generated: {len(list(self.output_dir.glob('*')))}")
            logger.info("="*60 + "\n")
            
        except Exception as e:
            logger.error(f"Error generating EDA report: {str(e)}")
            raise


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
        sample_data = pd.DataFrame({
            'Date': dates,
            'Open': np.random.uniform(100, 200, 100),
            'High': np.random.uniform(200, 300, 100),
            'Low': np.random.uniform(50, 100, 100),
            'Close': np.random.uniform(100, 200, 100),
            'Adj Close': np.random.uniform(100, 200, 100),
            'Volume': np.random.uniform(1000000, 2000000, 100),
            'Crypto': [crypto] * 100
        })
        all_data.append(sample_data)
    
    df = pd.concat(all_data, ignore_index=True)
    df['Daily_Return'] = df.groupby('Crypto')['Close'].pct_change()
    
    # Generate EDA report
    eda = CryptoEDA()
    eda.generate_report(df)