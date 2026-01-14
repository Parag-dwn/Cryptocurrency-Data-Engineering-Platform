
import click
import sys
from pathlib import Path
from datetime import datetime
import pandas as pd

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_ingestion.data_loader import CryptoDataLoader
from src.data_processing.cleaner import DataCleaner
from src.data_processing.feature_engineering import FeatureEngineer
from src.ml_models.price_predictor import CryptoPricePredictor
from src.utils.logger import setup_logger

logger = setup_logger(level="INFO")


@click.group()
@click.version_option(version='1.0.0')
def cli():
    """
    Cryptocurrency Analytics Platform CLI
    
    Manage data, train models, and generate insights from the command line.
    """
    pass


@cli.command()
@click.option('--path', default='./data/raw', help='Path to raw data directory')
def validate(path):
    """Validate cryptocurrency data files"""
    click.echo(f"🔍 Validating data in {path}...")
    
    loader = CryptoDataLoader(path)
    df = loader.load_all_cryptos()
    
    if df.empty:
        click.echo("❌ No data found!", err=True)
        sys.exit(1)
    
    summary = loader.get_data_summary(df)
    
    click.echo(f"\n✅ Validation complete!")
    click.echo(f"  Total records: {summary['total_records']:,}")
    click.echo(f"  Cryptocurrencies: {summary['cryptocurrencies']}")
    click.echo(f"  Date range: {summary['date_range']['start']} to {summary['date_range']['end']}")


@cli.command()
@click.option('--input', '-i', required=True, help='Input CSV file')
@click.option('--output', '-o', required=True, help='Output CSV file')
@click.option('--remove-outliers/--keep-outliers', default=True, help='Remove outliers')
def clean(input, output, remove_outliers):
    """Clean cryptocurrency data"""
    click.echo(f"🧹 Cleaning data from {input}...")
    
    df = pd.read_csv(input)
    df['Date'] = pd.to_datetime(df['Date'])
    
    cleaner = DataCleaner()
    df_clean = cleaner.clean_pipeline(df, remove_outliers=remove_outliers)
    
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(output_path, index=False)
    
    click.echo(f"✅ Cleaned data saved to {output}")
    click.echo(f"  Records: {len(df_clean):,}")


@cli.command()
@click.option('--input', '-i', required=True, help='Input CSV file')
@click.option('--output', '-o', required=True, help='Output CSV file')
def engineer(input, output):
    """Create features from cryptocurrency data"""
    click.echo(f"🔧 Engineering features from {input}...")
    
    df = pd.read_csv(input)
    df['Date'] = pd.to_datetime(df['Date'])
    
    engineer = FeatureEngineer()
    
    with click.progressbar(length=5, label='Creating features') as bar:
        df_features = engineer.create_returns(df)
        bar.update(1)
        
        df_features = engineer.create_technical_indicators(df_features)
        bar.update(1)
        
        df_features = engineer.create_lag_features(df_features)
        bar.update(1)
        
        df_features = engineer.create_rolling_features(df_features)
        bar.update(1)
        
        df_features = engineer.create_time_features(df_features)
        bar.update(1)
    
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_features.to_csv(output_path, index=False)
    
    click.echo(f"✅ Features saved to {output}")
    click.echo(f"  Total features: {len(df_features.columns)}")
    click.echo(f"  Records: {len(df_features):,}")


@cli.command()
@click.option('--data', '-d', required=True, help='Feature data CSV file')
@click.option('--crypto', '-c', required=True, help='Cryptocurrency name')
@click.option('--model', '-m', default='xgb', type=click.Choice(['linear', 'rf', 'xgb']))
@click.option('--test-size', default=0.2, help='Test set size (0-1)')
def train(data, crypto, model, test_size):
    """Train prediction model for a cryptocurrency"""
    click.echo(f"🤖 Training {model} model for {crypto}...")
    
    df = pd.read_csv(data)
    df['Date'] = pd.to_datetime(df['Date'])
    
    predictor = CryptoPricePredictor()
    
    # Prepare data
    X, y, _, feature_cols = predictor.prepare_data(df, crypto)
    X_train, X_test, y_train, y_test = predictor.split_data(X, y, test_size=test_size)
    X_train_scaled, X_test_scaled = predictor.scale_features(X_train, X_test, crypto)
    
    # Train model
    with click.progressbar(length=1, label=f'Training {model}') as bar:
        if model == 'linear':
            trained_model = predictor.train_linear_regression(X_train_scaled, y_train, crypto)
        elif model == 'rf':
            trained_model = predictor.train_random_forest(X_train_scaled, y_train, crypto)
        else:
            trained_model = predictor.train_xgboost(X_train_scaled, y_train, crypto)
        bar.update(1)
    
    # Evaluate
    results = predictor.evaluate_model(trained_model, X_test_scaled, y_test, model)
    
    # Save
    predictor.save_models(crypto)
    
    click.echo(f"\n✅ Model trained successfully!")
    click.echo(f"  R² Score: {results['r2']:.4f}")
    click.echo(f"  RMSE: ${results['rmse']:.2f}")
    click.echo(f"  MAPE: {results['mape']:.2f}%")


@cli.command()
@click.option('--crypto', '-c', required=True, help='Cryptocurrency name')
@click.option('--model', '-m', default='xgb', type=click.Choice(['linear', 'rf', 'xgb']))
@click.option('--days', '-d', default=7, help='Days to predict')
def predict(crypto, model, days):
    """Predict future prices"""
    click.echo(f"🔮 Predicting {crypto} prices for next {days} days...")
    
    predictor = CryptoPricePredictor()
    
    # Load model
    trained_model, scaler = predictor.load_model(crypto, model)
    
    if trained_model is None:
        click.echo(f"❌ Model not found for {crypto}. Train model first.", err=True)
        sys.exit(1)
    
    click.echo(f"\n✅ Loaded {model} model for {crypto}")
    click.echo(f"\nPredictions for next {days} days:")
    click.echo("  (Note: This is a simplified prediction)")
    
    for day in range(1, days + 1):
        click.echo(f"  Day {day}: Coming soon...")


@cli.command()
@click.option('--crypto', '-c', help='Specific cryptocurrency (optional)')
def stats(crypto):
    """Show statistics for cryptocurrency data"""
    click.echo("📊 Loading statistics...")
    
    loader = CryptoDataLoader('./data/raw')
    
    if crypto:
        df = loader.load_single_crypto(f"{crypto.lower()}.csv")
        if df is None:
            click.echo(f"❌ Data not found for {crypto}", err=True)
            sys.exit(1)
        cryptos = [crypto]
    else:
        df = loader.load_all_cryptos()
        cryptos = df['Crypto'].unique()
    
    click.echo(f"\n{'='*60}")
    click.echo(f"  Cryptocurrency Statistics")
    click.echo(f"{'='*60}\n")
    
    for c in cryptos[:10]:  # Limit to 10
        crypto_data = df[df['Crypto'] == c]
        
        click.echo(f"{c}:")
        click.echo(f"  Records: {len(crypto_data)}")
        click.echo(f"  Current Price: ${crypto_data['Close'].iloc[-1]:.2f}")
        click.echo(f"  Min Price: ${crypto_data['Close'].min():.2f}")
        click.echo(f"  Max Price: ${crypto_data['Close'].max():.2f}")
        click.echo(f"  Avg Volume: {crypto_data['Volume'].mean():,.0f}")
        click.echo()


@cli.command()
def list():
    """List available cryptocurrencies"""
    click.echo("📋 Available cryptocurrencies:\n")
    
    loader = CryptoDataLoader('./data/raw')
    df = loader.load_all_cryptos()
    
    if df.empty:
        click.echo("❌ No data found!", err=True)
        sys.exit(1)
    
    cryptos = sorted(df['Crypto'].unique())
    
    for i, crypto in enumerate(cryptos, 1):
        records = len(df[df['Crypto'] == crypto])
        click.echo(f"  {i:2d}. {crypto:<20} ({records:,} records)")
    
    click.echo(f"\nTotal: {len(cryptos)} cryptocurrencies")


@cli.command()
@click.option('--format', '-f', default='text', type=click.Choice(['text', 'json', 'html']))
@click.option('--output', '-o', help='Output file (optional)')
def report(format, output):
    """Generate analysis report"""
    click.echo(f"📄 Generating {format} report...")
    
    if format == 'html':
        from scripts.generate_report import generate_html_report
        
        df = pd.read_csv('./data/features/features_data.csv')
        df['Date'] = pd.to_datetime(df['Date'])
        
        output_file = output or './reports/analysis_report.html'
        generate_html_report(df, output_file)
        
        click.echo(f"✅ Report generated: {output_file}")
    else:
        click.echo("Text and JSON reports coming soon!")


@cli.command()
@click.option('--host', default='0.0.0.0', help='API host')
@click.option('--port', default=8000, help='API port')
@click.option('--reload/--no-reload', default=True, help='Auto-reload on changes')
def serve(host, port, reload):
    """Start API server"""
    click.echo(f"🚀 Starting API server on {host}:{port}...")
    
    import uvicorn
    from src.api.fastapi_app import app
    
    uvicorn.run(
        "src.api.fastapi_app:app",
        host=host,
        port=port,
        reload=reload
    )


@cli.command()
def version():
    """Show version information"""
    click.echo("Cryptocurrency Analytics Platform")
    click.echo("Version: 1.0.0")
    click.echo("Python: " + sys.version.split()[0])
    click.echo(f"Platform: {sys.platform}")


if __name__ == '__main__':
    cli()


# scripts/quick_start.py
"""
Quick Start Script
Automated setup and first run
"""

import subprocess
import sys
from pathlib import Path
import shutil

def check_python_version():
    """Check if Python version is compatible"""
    if sys.version_info < (3, 9):
        print("❌ Python 3.9 or higher required")
        sys.exit(1)
    print(f"✅ Python {sys.version.split()[0]} detected")

def create_directories():
    """Create necessary directories"""
    print("\n📁 Creating directories...")
    
    directories = [
        "data/raw",
        "data/processed", 
        "data/features",
        "data/models",
        "logs",
        "reports/eda",
        "reports/time_series",
        "reports/correlation",
        "reports/models"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
    
    print("✅ Directories created")

def setup_environment():
    """Setup .env file"""
    print("\n⚙️  Setting up environment...")
    
    env_example = Path(".env.example")
    env_file = Path(".env")
    
    if not env_file.exists() and env_example.exists():
        shutil.copy(env_example, env_file)
        print("✅ .env file created (please configure it)")
    else:
        print("⚠️  .env file already exists")

def install_dependencies():
    """Install Python dependencies"""
    print("\n📦 Installing dependencies...")
    
    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--upgrade", "pip"],
            check=True
        )
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
            check=True
        )
        print("✅ Dependencies installed")
    except subprocess.CalledProcessError:
        print("❌ Failed to install dependencies")
        sys.exit(1)

def check_data_files():
    """Check if data files exist"""
    print("\n📊 Checking for data files...")
    
    data_dir = Path("data/raw")
    csv_files = list(data_dir.glob("*.csv"))
    
    if csv_files:
        print(f"✅ Found {len(csv_files)} CSV files")
        for f in csv_files[:5]:
            print(f"   - {f.name}")
        if len(csv_files) > 5:
            print(f"   ... and {len(csv_files) - 5} more")
    else:
        print("⚠️  No CSV files found in data/raw/")
        print("   Please add your cryptocurrency data files")

def main():
    """Main quick start function"""
    print("="*60)
    print("  Cryptocurrency Analytics Platform - Quick Start")
    print("="*60)
    
    check_python_version()
    create_directories()
    setup_environment()
    
    response = input("\nInstall dependencies? (y/n): ")
    if response.lower() == 'y':
        install_dependencies()
    
    check_data_files()
    
    print("\n" + "="*60)
    print("  Setup Complete!")
    print("="*60)
    print("\nNext steps:")
    print("  1. Configure .env file with your settings")
    print("  2. Place CSV files in data/raw/")
    print("  3. Run: python scripts/run_pipeline.py")
    print("\nOr use the CLI:")
    print("  python scripts/cli.py --help")
    print("\nFor more info, see README.md")

if __name__ == "__main__":
    main()