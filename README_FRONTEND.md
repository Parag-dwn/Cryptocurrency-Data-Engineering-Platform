 🎨 Frontend Dashboard Guide

## Quick Start

### Option 1: Using Python Script
```bash
python scripts/start_frontend.py
```

### Option 2: Using Shell Script
```bash
# Windows
scripts\start_frontend.bat

# Linux/Mac
chmod +x scripts/start_frontend.sh
./scripts/start_frontend.sh
```

### Option 3: Direct Streamlit Command
```bash
streamlit run app.py
```

### Option 4: Quick Demo (Sample Data + Dashboard)
```bash
python scripts/quick_demo.py
```

## Installation

### Install Frontend Dependencies
```bash
pip install streamlit plotly streamlit-option-menu
```

Or install from requirements:
```bash
pip install -r requirements_frontend.txt
```

## Dashboard Features

### 🏠 Home Page
- Platform overview
- Quick statistics
- Getting started guide

### 📊 Dashboard
- Real-time cryptocurrency metrics
- Interactive price charts (candlestick)
- Volume analysis
- Key statistics

### 📈 Analytics
- Multi-crypto price comparison
- Returns distribution analysis
- Volatility analysis
- Technical indicators

### 🤖 ML Predictions
- Train machine learning models
- Model performance comparison
- Save and load trained models
- Make predictions

### 🔗 Correlation
- Correlation matrix heatmap
- Find highly correlated pairs
- Multi-crypto analysis

### ⚙️ Settings
- Configuration management
- Pipeline controls
- About information

## Usage Tips

1. **Load Data First**: Click "Load/Reload Data" in the sidebar
2. **Navigate**: Use the sidebar dropdown to switch between pages
3. **Select Cryptos**: Most pages have crypto selectors
4. **Interactive Charts**: Hover over charts for details, zoom, pan
5. **Export**: Use Plotly's built-in export features

## Accessing the Dashboard

Once started, the dashboard will be available at:
- **Local**: http://localhost:8501
- **Network**: http://YOUR_IP:8501 (if accessible)

## Keyboard Shortcuts

- **R**: Rerun the app
- **C**: Clear cache
- **Ctrl+S**: Save (in code editor)

## Troubleshooting

### Port Already in Use
```bash
# Use different port
streamlit run app.py --server.port=8502
```

### Data Not Loading
1. Ensure CSV files are in `./data/raw/`
2. Check file format (must have required columns)
3. Run pipeline first: `python scripts/run_pipeline_simple.py`

### Charts Not Displaying
```bash
# Reinstall plotly
pip install --upgrade plotly
```

## Configuration

Edit `.streamlit/config.toml` to customize:
```toml
[theme]
primaryColor = "#1f77b4"
backgroundColor = "#ffffff"
secondaryBackgroundColor = "#f0f2f6"

[server]
port = 8501
address = "localhost"
```

## Advanced Usage

### Running on Different Port
```bash
streamlit run app.py --server.port=9000
```

### Running on Network
```bash
streamlit run app.py --server.address=0.0.0.0
```

### Headless Mode (No Browser)
```bash
streamlit run app.py --server.headless=true
```

## Performance Tips

1. **Cache Data**: App uses `st.session_state` for caching
2. **Limit Data**: Use date range selectors to reduce load
3. **Clear Cache**: Use "Clear Cache" in Streamlit menu
4. **Close Tabs**: Close unused browser tabs

## Screenshots

The dashboard includes:
- 📊 Interactive candlestick charts
- 📈 Line charts with multiple cryptos
- 🔥 Heatmaps for correlations
- 📉 Distribution plots
- 🎯 Real-time metrics

## Next Steps

1. Load your cryptocurrency data
2. Explore the dashboard features
3. Train ML models
4. Analyze correlations
5. Make predictions

## Support

For issues or questions:
- Check logs in terminal
- Review error messages in dashboard
- Ensure all dependencies installed
- Verify data format

---
**Built with Streamlit 🎈**