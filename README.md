# 🚀 Cryptocurrency Data Engineering Platform

A comprehensive, production-ready end-to-end data engineering project for analyzing the Top 50 cryptocurrencies. This platform includes data ingestion, cleaning, feature engineering, time-series analysis, machine learning models, MCP server integration, and an AI-powered analytics API.

## 📋 Table of Contents

- [Features](#features)
- [Architecture](#architecture)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Usage](#usage)
- [API Documentation](#api-documentation)
- [MCP Server Integration](#mcp-server-integration)
- [Machine Learning Models](#machine-learning-models)
- [Contributing](#contributing)

## ✨ Features

### Data Engineering
- **Automated Data Ingestion**: Load and validate cryptocurrency data from CSV files
- **Data Quality Checks**: Comprehensive validation and quality assurance
- **Data Cleaning**: Handle missing values, remove outliers, deduplicate records
- **Feature Engineering**: Create 50+ technical indicators and features
  - Technical indicators (SMA, EMA, RSI, MACD, Bollinger Bands, ATR)
  - Lag features and rolling statistics
  - Time-based features
  - Returns and volatility metrics

### Analytics
- **Exploratory Data Analysis (EDA)**: Automated report generation with visualizations
- **Time Series Analysis**: 
  - Stationarity testing (ADF test)
  - Seasonal decomposition
  - Autocorrelation analysis (ACF/PACF)
- **Correlation Analysis**: Inter-cryptocurrency correlation matrices
- **Trend Analysis**: Identify market trends and patterns

### Machine Learning
- **Multiple Algorithms**: Linear Regression, Random Forest, XGBoost
- **Price Prediction**: Forecast future cryptocurrency prices
- **Model Evaluation**: Comprehensive metrics (RMSE, MAE, R², MAPE)
- **Feature Importance**: Understand key drivers of price movements

### MCP Server & Agentic AI
- **Model Context Protocol (MCP)**: Expose analytics as tools for AI agents
- **Agentic Analytics**: AI-powered insights using Claude API
- **Tool Suite**:
  - Get crypto summaries
  - Analyze price trends
  - Compare cryptocurrencies
  - Generate predictions
  - Portfolio recommendations

### API & Database
- **RESTful API**: FastAPI-based endpoints for data access
- **Database Integration**: SQLAlchemy with PostgreSQL/SQLite support
- **Real-time Queries**: Fast data retrieval with optimized indexes

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     DATA SOURCES (CSV)                      │
│              Top 50 Cryptocurrencies (OHLCV)                │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│               DATA INGESTION & VALIDATION                   │
│  • Load CSV files    • Schema validation                    │
│  • Data quality checks    • Summary statistics              │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│                  DATA PROCESSING                            │
│  • Handle missing values    • Remove outliers               │
│  • Deduplicate records      • Data normalization            │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│               FEATURE ENGINEERING                           │
│  • Technical indicators (50+)    • Lag features             │
│  • Rolling statistics            • Time features            │
└────────────────────┬────────────────────────────────────────┘
                     │
         ┌───────────┴───────────┐
         ▼                       ▼
┌──────────────────┐    ┌──────────────────┐
│    ANALYTICS     │    │  ML MODELS       │
│  • EDA           │    │  • Training      │
│  • Time Series   │    │  • Evaluation    │
│  • Correlation   │    │  • Prediction    │
└────────┬─────────┘    └─────────┬────────┘
         │                        │
         └───────────┬────────────┘
                     ▼
┌─────────────────────────────────────────────────────────────┐
│                  MCP SERVER & API                           │
│  • MCP Tools    • FastAPI Endpoints                         │
│  • Agentic AI   • Database Access                           │
└─────────────────────────────────────────────────────────────┘
```

## 🔧 Installation

### Prerequisites

- Python 3.9+
- pip or conda
- Git

### Step 1: Clone Repository

```bash
git clone <repository-url>
cd crypto_analytics_platform
```

### Step 2: Create Virtual Environment

```bash
# Using venv
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Or using conda
conda create -n crypto_analytics python=3.9
conda activate crypto_analytics
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure Environment

```bash
# Copy example env file
cp .env.example .env

# Edit .env with your configuration
nano .env
```

Required environment variables:
```bash
# Database
DB_HOST=localhost
DB_PORT=5432
DB_NAME=crypto_analytics
DB_USER=your_user
DB_PASSWORD=your_password

# API Keys (optional, for AI features)
ANTHROPIC_API_KEY=your_anthropic_key

# Paths
RAW_DATA_PATH=./data/raw
PROCESSED_DATA_PATH=./data/processed
```

### Step 5: Prepare Data

Place your cryptocurrency CSV files in `./data/raw/`:

```bash
mkdir -p data/raw
# Copy your CSV files to data/raw/
# Files should be named: bitcoin.csv, ethereum.csv, etc.
```

## 📁 Project Structure

```
crypto_analytics_platform/
├── config/                      # Configuration files
│   ├── __init__.py
│   ├── config.yaml             # Main config
│   └── logging_config.py       # Logging setup
├── data/
│   ├── raw/                    # Raw CSV files
│   ├── processed/              # Cleaned data
│   ├── features/               # Feature-engineered data
│   └── models/                 # Trained ML models
├── src/
│   ├── data_ingestion/         # Data loading & validation
│   ├── data_processing/        # Cleaning & feature engineering
│   ├── analytics/              # EDA & analysis
│   ├── ml_models/              # ML training & prediction
│   ├── mcp_integration/        # MCP server & AI agents
│   ├── database/               # Database management
│   ├── api/                    # FastAPI application
│   └── utils/                  # Utility functions
├── scripts/
│   ├── run_pipeline.py         # Main pipeline script
│   └── train_models.py         # Model training script
├── notebooks/                  # Jupyter notebooks
├── tests/                      # Unit tests
├── reports/                    # Generated reports & plots
└── docs/                       # Documentation
```

## 🚀 Usage

### Run Complete Pipeline

Execute the entire data engineering pipeline:

```bash
python scripts/run_pipeline.py
```

This will:
1. Load and validate data
2. Clean and process data
3. Engineer features
4. Perform EDA and generate reports
5. Train machine learning models
6. Demo MCP server capabilities

### Individual Components

#### Data Ingestion

```python
from src.data_ingestion.data_loader import CryptoDataLoader

loader = CryptoDataLoader("./data/raw")
df = loader.load_all_cryptos()
summary = loader.get_data_summary(df)
```

#### Data Cleaning

```python
from src.data_processing.cleaner import DataCleaner

cleaner = DataCleaner()
df_clean = cleaner.clean_pipeline(df, remove_outliers=True)
```

#### Feature Engineering

```python
from src.data_processing.feature_engineering import FeatureEngineer

engineer = FeatureEngineer()
df_features = engineer.engineer_all_features(df_clean)
```

#### Machine Learning

```python
from src.ml_models.price_predictor import CryptoPricePredictor

predictor = CryptoPricePredictor()
results = predictor.train_all_models(df_features, "bitcoin")
```

#### MCP Server

```python
from src.mcp_integration.mcp_server import MCPServer

mcp = MCPServer(data_loader, analyzer)

# Get crypto summary
result = mcp.handle_request(
    "get_crypto_summary",
    {"crypto_name": "bitcoin"}
)
```

### Start API Server

```bash
# Start FastAPI server
uvicorn src.api.fastapi_app:app --reload --host 0.0.0.0 --port 8000
```

Access API documentation at: http://localhost:8000/docs

## 📡 API Documentation

### Endpoints

#### GET /health
Health check endpoint

**Response:**
```json
{
  "status": "healthy",
  "timestamp": "2026-01-07T10:30:00"
}
```

#### POST /api/summary
Get comprehensive summary for a cryptocurrency

**Request:**
```json
{
  "crypto_name": "bitcoin",
  "start_date": "2024-01-01",
  "end_date": "2024-12-31"
}
```

**Response:**
```json
{
  "crypto": "bitcoin",
  "period": {
    "start": "2024-01-01",
    "end": "2024-12-31",
    "days": 365
  },
  "price_stats": {
    "current": 45000.00,
    "min": 30000.00,
    "max": 50000.00,
    "mean": 42000.00
  },
  "returns": {
    "daily_mean": 0.15,
    "total_return": 35.5
  }
}
```

#### POST /api/trend
Analyze price trends

**Request:**
```json
{
  "crypto_name": "ethereum",
  "period": 30
}
```

#### POST /api/compare
Compare multiple cryptocurrencies

**Request:**
```json
{
  "crypto_list": ["bitcoin", "ethereum", "solana"],
  "metric": "returns"
}
```

#### GET /api/cryptos
List all available cryptocurrencies

#### GET /api/crypto/{crypto_name}/history
Get historical price data

## 🤖 MCP Server Integration

The platform includes a Model Context Protocol (MCP) server that exposes analytics capabilities as tools for AI agents.

### Available Tools

1. **get_crypto_summary**: Get comprehensive statistics
2. **analyze_price_trend**: Analyze trends and momentum
3. **compare_cryptos**: Compare multiple cryptocurrencies
4. **get_correlation**: Calculate correlations
5. **predict_price**: Forecast future prices

### Using with AI Agents

```python
from src.mcp_integration.agentic_analytics import AgenticAnalytics

agentic = AgenticAnalytics(mcp_server)

# Generate AI insights
insights = agentic.generate_insights("bitcoin")

# Get portfolio recommendations
recommendations = agentic.recommend_portfolio(
    ["bitcoin", "ethereum", "solana"],
    risk_tolerance="moderate"
)
```

## 🤖 Machine Learning Models

### Supported Algorithms

1. **Linear Regression**: Baseline model
2. **Random Forest**: Ensemble method with feature importance
3. **XGBoost**: Gradient boosting for high accuracy

### Training

```bash
python scripts/train_models.py --crypto bitcoin --test-size 0.2
```

### Evaluation Metrics

- RMSE (Root Mean Squared Error)
- MAE (Mean Absolute Error)
- R² (Coefficient of Determination)
- MAPE (Mean Absolute Percentage Error)

### Model Persistence

Models are saved in `./data/models/` with naming convention:
- `{crypto_name}_{model_type}.joblib`
- `{crypto_name}_scaler.joblib`

## 📊 Generated Outputs

The pipeline generates the following outputs:

### Data Files
- `data/processed/cleaned_data.csv` - Cleaned dataset
- `data/features/features_data.csv` - Feature-engineered dataset

### Reports
- `reports/eda/summary_statistics.csv` - Statistical summaries
- `reports/eda/*.png` - Visualization plots
- `reports/time_series/*.png` - Time series analysis
- `reports/models/*.png` - Model evaluation plots

### Models
- `data/models/{crypto}_{algorithm}.joblib` - Trained models
- `data/models/{crypto}_scaler.joblib` - Feature scalers

## 🧪 Testing

Run unit tests:

```bash
pytest tests/ -v --cov=src
```

## 📝 Configuration

Edit `config/config.yaml` to customize:

- Data paths
- Processing parameters
- Feature engineering settings
- Model hyperparameters
- API configuration

## 🐛 Troubleshooting

### Issue: No data loaded
**Solution**: Ensure CSV files are in `./data/raw/` with correct format

### Issue: Missing dependencies
**Solution**: Run `pip install -r requirements.txt` again

### Issue: Database connection error
**Solution**: Check `.env` database credentials

### Issue: API key not working
**Solution**: Verify `ANTHROPIC_API_KEY` in `.env`

## 📚 Documentation

Detailed documentation available in `docs/`:
- Architecture overview
- API documentation
- User guide
- Development guide

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📄 License

MIT License - See LICENSE file for details

## 🙏 Acknowledgments

- Data source: Yahoo Finance via yfinance
- Libraries: pandas, scikit-learn, XGBoost, FastAPI, SQLAlchemy
- AI Integration: Anthropic Claude API

## 📧 Contact

For questions or support, please open an issue on GitHub.

---

**Built with ❤️ for cryptocurrency data analysis**
