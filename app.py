
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
import sys
from datetime import datetime, timedelta

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.data_ingestion.data_loader import CryptoDataLoader
from src.analytics.eda import CryptoEDA
from src.analytics.correlation_analysis import CorrelationAnalyzer
from src.ml_models.price_predictor import CryptoPricePredictor
from src.ml_models.prediction_service import PredictionService
from src.frontend.mcp_integration import MCPFrontendService
import json

# Page configuration
st.set_page_config(
    page_title="Crypto Analytics Platform",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .stMetric {
        background-color: #f0f2f6;
        padding: 10px;
        border-radius: 5px;
    }
    h1 {
        color: #1f77b4;
    }
    .sidebar .sidebar-content {
        background-color: #f8f9fa;
    }
    </style>
    """, unsafe_allow_html=True)

# Initialize session state
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False
if 'df' not in st.session_state:
    st.session_state.df = None

# Sidebar
st.sidebar.title("🚀 Crypto Analytics")
st.sidebar.markdown("---")

# Navigation

page = st.sidebar.selectbox(
    "Navigation",
    ["🏠 Home", "📊 Dashboard", "📈 Analytics", "🤖 ML Predictions", 
     "🔗 Correlation", "🧠 MCP Analytics", "⚙️ Settings"]  # Added MCP Analytics
)


# Data loading section
st.sidebar.markdown("---")
st.sidebar.subheader("Data Management")

if st.sidebar.button("🔄 Load/Reload Data"):
    with st.spinner("Loading cryptocurrency data..."):
        try:
            loader = CryptoDataLoader("./data/raw")
            df = loader.load_all_cryptos()
            
            if not df.empty:
                st.session_state.df = df
                st.session_state.data_loaded = True
                st.sidebar.success(f"✓ Loaded {len(df):,} records")
                st.sidebar.info(f"📅 {df['Date'].min().date()} to {df['Date'].max().date()}")
                st.sidebar.info(f"💰 {df['Crypto'].nunique()} cryptocurrencies")
            else:
                st.sidebar.error("No data loaded")
        except Exception as e:
            st.sidebar.error(f"Error loading data: {str(e)}")

# Display data status
if st.session_state.data_loaded:
    st.sidebar.success("✓ Data Loaded")
else:
    st.sidebar.warning("⚠ No data loaded")

st.sidebar.markdown("---")

# Main content
if page == "🏠 Home":
    st.title("📈 Cryptocurrency Analytics Platform")
    st.markdown("### Welcome to the End-to-End Crypto Data Engineering & Analytics Platform")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Platform Version", "1.0.0")
    with col2:
        st.metric("Models Available", "3")
    with col3:
        if st.session_state.data_loaded:
            st.metric("Cryptos Loaded", st.session_state.df['Crypto'].nunique())
        else:
            st.metric("Cryptos Loaded", "0")
    with col4:
        if st.session_state.data_loaded:
            st.metric("Total Records", f"{len(st.session_state.df):,}")
        else:
            st.metric("Total Records", "0")
    
    st.markdown("---")
    
    # Feature overview
    st.markdown("### 🎯 Platform Features")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        #### 📊 Data Analytics
        - Real-time cryptocurrency data loading
        - Exploratory Data Analysis (EDA)
        - Time series decomposition
        - Statistical analysis
        
        #### 🤖 Machine Learning
        - Price prediction models
        - Multiple algorithms (Linear, RF, XGBoost)
        - Model performance comparison
        - Feature importance analysis
        """)
    
    with col2:
        st.markdown("""
        #### 📈 Visualizations
        - Interactive price charts
        - Volume analysis
        - Returns distribution
        - Correlation heatmaps
        
        #### 🔗 Advanced Features
        - Multi-crypto correlation
        - Portfolio analysis
        - Risk metrics
        - Technical indicators
        """)
    
    st.markdown("---")
    
    # Quick start guide
    st.markdown("### 🚀 Quick Start")
    st.markdown("""
    1. Click **'Load/Reload Data'** in the sidebar to load cryptocurrency data
    2. Navigate to **Dashboard** to view overview statistics
    3. Explore **Analytics** for detailed analysis and visualizations
    4. Use **ML Predictions** to train models and make forecasts
    5. Check **Correlation** to analyze relationships between cryptocurrencies
    """)
    
    if not st.session_state.data_loaded:
        st.warning("⚠️ Please load data using the sidebar to get started!")

elif page == "📊 Dashboard":
    st.title("📊 Cryptocurrency Dashboard")
    
    if not st.session_state.data_loaded:
        st.warning("⚠️ Please load data first using the sidebar!")
    else:
        df = st.session_state.df
        
        # Crypto selector
        selected_crypto = st.selectbox(
            "Select Cryptocurrency",
            options=sorted(df['Crypto'].unique())
        )
        
        # Filter data for selected crypto
        crypto_df = df[df['Crypto'] == selected_crypto].sort_values('Date')
        
        # Key metrics
        st.markdown("### 📊 Key Metrics")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            current_price = crypto_df['Close'].iloc[-1]
            st.metric("Current Price", f"${current_price:,.2f}")
        
        with col2:
            price_change = crypto_df['Close'].iloc[-1] - crypto_df['Close'].iloc[-2]
            price_change_pct = (price_change / crypto_df['Close'].iloc[-2]) * 100
            st.metric("24h Change", f"${price_change:,.2f}", f"{price_change_pct:.2f}%")
        
        with col3:
            high_24h = crypto_df['High'].iloc[-1]
            st.metric("24h High", f"${high_24h:,.2f}")
        
        with col4:
            volume = crypto_df['Volume'].iloc[-1]
            st.metric("24h Volume", f"{volume:,.0f}")
        
        st.markdown("---")
        
        # Price chart
        st.markdown("### 📈 Price History")
        
        # Date range selector
        col1, col2 = st.columns(2)
        with col1:
            days_back = st.slider("Days to display", 7, 365, 90)
        
        recent_data = crypto_df.tail(days_back)
        
        fig = go.Figure()
        fig.add_trace(go.Candlestick(
            x=recent_data['Date'],
            open=recent_data['Open'],
            high=recent_data['High'],
            low=recent_data['Low'],
            close=recent_data['Close'],
            name=selected_crypto
        ))
        
        fig.update_layout(
            title=f"{selected_crypto} Price Chart (Last {days_back} days)",
            yaxis_title="Price (USD)",
            xaxis_title="Date",
            height=500,
            template="plotly_white"
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Volume chart
        st.markdown("### 📊 Trading Volume")
        
        fig_volume = go.Figure()
        fig_volume.add_trace(go.Bar(
            x=recent_data['Date'],
            y=recent_data['Volume'],
            name="Volume",
            marker_color='lightblue'
        ))
        
        fig_volume.update_layout(
            title=f"{selected_crypto} Trading Volume",
            yaxis_title="Volume",
            xaxis_title="Date",
            height=300,
            template="plotly_white"
        )
        
        st.plotly_chart(fig_volume, use_container_width=True)
        
        # Statistics table
        st.markdown("### 📋 Statistics")
        
        stats_df = pd.DataFrame({
            'Metric': ['Min Price', 'Max Price', 'Average Price', 'Std Dev', 'Total Records'],
            'Value': [
                f"${crypto_df['Close'].min():,.2f}",
                f"${crypto_df['Close'].max():,.2f}",
                f"${crypto_df['Close'].mean():,.2f}",
                f"${crypto_df['Close'].std():,.2f}",
                f"{len(crypto_df):,}"
            ]
        })
        
        st.dataframe(stats_df, use_container_width=True)

elif page == "📈 Analytics":
    st.title("📈 Advanced Analytics")
    
    if not st.session_state.data_loaded:
        st.warning("⚠️ Please load data first using the sidebar!")
    else:
        df = st.session_state.df
        
        # Analytics type selector
        analysis_type = st.selectbox(
            "Select Analysis Type",
            ["Price Comparison", "Returns Analysis", "Volatility Analysis", "Technical Indicators"]
        )
        
        if analysis_type == "Price Comparison":
            st.markdown("### 📊 Multi-Crypto Price Comparison")
            
            # Crypto selector (multi-select)
            selected_cryptos = st.multiselect(
                "Select cryptocurrencies to compare (max 5)",
                options=sorted(df['Crypto'].unique()),
                default=sorted(df['Crypto'].unique())[:3],
                max_selections=5
            )
            
            if selected_cryptos:
                fig = go.Figure()
                
                for crypto in selected_cryptos:
                    crypto_data = df[df['Crypto'] == crypto].sort_values('Date')
                    # Normalize to 100 at start
                    normalized = (crypto_data['Close'] / crypto_data['Close'].iloc[0]) * 100
                    
                    fig.add_trace(go.Scatter(
                        x=crypto_data['Date'],
                        y=normalized,
                        mode='lines',
                        name=crypto,
                        line=dict(width=2)
                    ))
                
                fig.update_layout(
                    title="Normalized Price Comparison (Base = 100)",
                    yaxis_title="Normalized Price",
                    xaxis_title="Date",
                    height=600,
                    template="plotly_white",
                    hovermode='x unified'
                )
                
                st.plotly_chart(fig, use_container_width=True)
        
        elif analysis_type == "Returns Analysis":
            st.markdown("### 📊 Returns Distribution")
            
            selected_crypto = st.selectbox(
                "Select Cryptocurrency",
                options=sorted(df['Crypto'].unique())
            )
            
            crypto_df = df[df['Crypto'] == selected_crypto].sort_values('Date')
            crypto_df['Daily_Return'] = crypto_df['Close'].pct_change() * 100
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Histogram
                fig_hist = px.histogram(
                    crypto_df.dropna(subset=['Daily_Return']),
                    x='Daily_Return',
                    nbins=50,
                    title=f"{selected_crypto} - Daily Returns Distribution"
                )
                fig_hist.update_layout(
                    xaxis_title="Daily Return (%)",
                    yaxis_title="Frequency",
                    template="plotly_white"
                )
                st.plotly_chart(fig_hist, use_container_width=True)
            
            with col2:
                # Returns over time
                fig_returns = go.Figure()
                fig_returns.add_trace(go.Scatter(
                    x=crypto_df['Date'],
                    y=crypto_df['Daily_Return'],
                    mode='lines',
                    name='Daily Returns',
                    line=dict(width=1)
                ))
                fig_returns.add_hline(y=0, line_dash="dash", line_color="red")
                fig_returns.update_layout(
                    title=f"{selected_crypto} - Daily Returns Over Time",
                    xaxis_title="Date",
                    yaxis_title="Daily Return (%)",
                    template="plotly_white"
                )
                st.plotly_chart(fig_returns, use_container_width=True)
            
            # Statistics
            st.markdown("#### Returns Statistics")
            col1, col2, col3, col4 = st.columns(4)
            
            returns = crypto_df['Daily_Return'].dropna()
            
            with col1:
                st.metric("Mean Return", f"{returns.mean():.3f}%")
            with col2:
                st.metric("Std Dev", f"{returns.std():.3f}%")
            with col3:
                st.metric("Min Return", f"{returns.min():.3f}%")
            with col4:
                st.metric("Max Return", f"{returns.max():.3f}%")

elif page == "🤖 ML Predictions":
    st.title("🤖 Machine Learning Predictions")
    
    if not st.session_state.data_loaded:
        st.warning("⚠️ Please load data first using the sidebar!")
    else:
        # Create tabs for different ML features
        tab1, tab2 = st.tabs(["📈 Future Price Prediction", "🎯 Model Training"])
        
        # TAB 1: FUTURE PRICE PREDICTION
        with tab1:
            st.markdown("### 🔮 Predict Future Cryptocurrency Prices")
            
            # Check if feature data exists
            features_path = Path("./data/features/features_data.csv")
            
            if not features_path.exists():
                st.warning("⚠️ Feature-engineered data not found.")
                st.info("Please run: `python scripts/run_pipeline.py` to generate features")
            else:
                # Load feature data
                df_features = pd.read_csv(features_path)
                df_features['Date'] = pd.to_datetime(df_features['Date'])
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    selected_crypto = st.selectbox(
                        "Select Cryptocurrency",
                        options=sorted(df_features['Crypto'].unique()),
                        key="pred_crypto"
                    )
                
                with col2:
                    days_ahead = st.slider(
                        "Days to Predict",
                        min_value=1,
                        max_value=30,
                        value=7,
                        help="Number of days into the future to predict"
                    )
                
                with col3:
                    model_type_map = {
                        "XGBoost (Recommended)": "xgb",
                        "Random Forest": "rf",
                        "Linear Regression": "linear"
                    }
                    model_display = st.selectbox(
                        "Select Model",
                        options=list(model_type_map.keys()),
                        key="pred_model"
                    )
                    model_type = model_type_map[model_display]
                
                # Check if model exists
                models_dir = Path("./data/models")
                model_file = models_dir / f"{selected_crypto}_{model_type}.joblib"
                
                if not model_file.exists():
                    st.warning(f"⚠️ {model_display} model not found for {selected_crypto}")
                    st.info("Please train the model first in the 'Model Training' tab")
                else:
                    # Prediction button
                    if st.button("🚀 Generate Predictions", type="primary", use_container_width=True):
                        with st.spinner(f"Generating {days_ahead}-day predictions..."):
                            try:
                                # Initialize prediction service
                                pred_service = PredictionService()
                                
                                # Make predictions
                                predictions = pred_service.predict_future_prices(
                                    df_features,
                                    selected_crypto,
                                    days_ahead=days_ahead,
                                    model_type=model_type
                                )
                                
                                # Display results
                                st.success("✓ Predictions generated successfully!")
                                
                                # Get prediction summary
                                pred_df = pred_service.get_prediction_summary(predictions)
                                
                                # Key metrics
                                st.markdown("### 📊 Prediction Summary")
                                
                                col1, col2, col3, col4 = st.columns(4)
                                
                                with col1:
                                    st.metric(
                                        "Current Price",
                                        f"${predictions['last_actual_price']:,.2f}",
                                        help="Last known actual price"
                                    )
                                
                                with col2:
                                    first_pred = predictions['predictions'][0]['predicted_price']
                                    change_1d = first_pred - predictions['last_actual_price']
                                    change_1d_pct = (change_1d / predictions['last_actual_price']) * 100
                                    st.metric(
                                        "Next Day Prediction",
                                        f"${first_pred:,.2f}",
                                        f"{change_1d_pct:+.2f}%"
                                    )
                                
                                with col3:
                                    last_pred = predictions['predictions'][-1]['predicted_price']
                                    change_nd = last_pred - predictions['last_actual_price']
                                    change_nd_pct = (change_nd / predictions['last_actual_price']) * 100
                                    st.metric(
                                        f"Day {days_ahead} Prediction",
                                        f"${last_pred:,.2f}",
                                        f"{change_nd_pct:+.2f}%"
                                    )
                                
                                with col4:
                                    trend = pred_service.calculate_price_trend(predictions)
                                    st.metric(
                                        "Trend",
                                        trend.split('(')[0].strip(),
                                        help=trend
                                    )
                                
                                # Interactive Chart
                                st.markdown("### 📈 Price Forecast Visualization")
                                
                                # Prepare data for chart
                                crypto_data = df_features[df_features['Crypto'] == selected_crypto].sort_values('Date')
                                historical = crypto_data.tail(60)[['Date', 'Close']].copy()
                                historical.columns = ['date', 'price']
                                historical['type'] = 'Historical'
                                
                                forecast = pred_df[['date', 'predicted_price']].copy()
                                forecast.columns = ['date', 'price']
                                forecast['type'] = 'Forecast'
                                
                                # Combine data
                                chart_data = pd.concat([historical, forecast], ignore_index=True)
                                
                                # Create figure
                                fig = go.Figure()
                                
                                # Historical prices
                                hist_data = chart_data[chart_data['type'] == 'Historical']
                                fig.add_trace(go.Scatter(
                                    x=hist_data['date'],
                                    y=hist_data['price'],
                                    mode='lines',
                                    name='Historical Price',
                                    line=dict(color='blue', width=2)
                                ))
                                
                                # Predicted prices
                                pred_data = chart_data[chart_data['type'] == 'Forecast']
                                fig.add_trace(go.Scatter(
                                    x=pred_data['date'],
                                    y=pred_data['price'],
                                    mode='lines+markers',
                                    name='Predicted Price',
                                    line=dict(color='red', width=2, dash='dash'),
                                    marker=dict(size=8)
                                ))
                                
                                # Add confidence interval
                                fig.add_trace(go.Scatter(
                                    x=pred_df['date'],
                                    y=pred_df['upper_bound'],
                                    mode='lines',
                                    name='Upper Bound (95%)',
                                    line=dict(width=0),
                                    showlegend=False
                                ))
                                
                                fig.add_trace(go.Scatter(
                                    x=pred_df['date'],
                                    y=pred_df['lower_bound'],
                                    mode='lines',
                                    name='Confidence Interval',
                                    fill='tonexty',
                                    fillcolor='rgba(255, 0, 0, 0.1)',
                                    line=dict(width=0)
                                ))
                                
                                fig.update_layout(
                                    title=f"{selected_crypto} - {days_ahead} Day Price Forecast",
                                    xaxis_title="Date",
                                    yaxis_title="Price (USD)",
                                    height=500,
                                    template="plotly_white",
                                    hovermode='x unified'
                                )
                                
                                st.plotly_chart(fig, use_container_width=True)
                                
                                # Detailed Predictions Table
                                st.markdown("### 📋 Detailed Predictions")
                                
                                display_df = pred_df.copy()
                                display_df['predicted_price'] = display_df['predicted_price'].apply(lambda x: f"${x:,.2f}")
                                display_df['lower_bound'] = display_df['lower_bound'].apply(lambda x: f"${x:,.2f}")
                                display_df['upper_bound'] = display_df['upper_bound'].apply(lambda x: f"${x:,.2f}")
                                display_df.columns = ['Date', 'Predicted Price', 'Lower Bound (95%)', 'Upper Bound (95%)', 'Days Ahead']
                                
                                st.dataframe(display_df, use_container_width=True)
                                
                                # Download button
                                csv = pred_df.to_csv(index=False)
                                st.download_button(
                                    label="📥 Download Predictions (CSV)",
                                    data=csv,
                                    file_name=f"{selected_crypto}_predictions_{datetime.now().strftime('%Y%m%d')}.csv",
                                    mime="text/csv",
                                    use_container_width=True
                                )
                                
                                # Disclaimer
                                st.info("""
                                **⚠️ Disclaimer:** These predictions are generated by machine learning models and should not be considered as financial advice. 
                                Cryptocurrency markets are highly volatile and unpredictable. Always do your own research and consult with financial advisors 
                                before making investment decisions.
                                """)
                                
                            except Exception as e:
                                st.error(f"Error generating predictions: {str(e)}")
                                st.info("Make sure you have trained the model first and the feature data is available.")
        
        # TAB 2: MODEL TRAINING (Keep existing code)
        with tab2:
            st.markdown("### 🎯 Train Prediction Models")
            
            features_path = Path("./data/features/features_data.csv")
            
            if not features_path.exists():
                st.warning("⚠️ Feature-engineered data not found. Please run the pipeline first.")
                st.info("Run: `python scripts/run_pipeline.py` to generate features")
            else:
                # Load feature data
                df_features = pd.read_csv(features_path)
                df_features['Date'] = pd.to_datetime(df_features['Date'])
                
                selected_crypto = st.selectbox(
                    "Select Cryptocurrency",
                    options=sorted(df_features['Crypto'].unique()),
                    key="train_crypto"
                )
                
                col1, col2 = st.columns(2)
                
                with col1:
                    model_type = st.selectbox(
                        "Select Model",
                        options=["XGBoost", "Random Forest", "Linear Regression"],
                        key="train_model"
                    )
                
                with col2:
                    test_size = st.slider("Test Set Size (%)", 10, 40, 20) / 100
                
                if st.button("🚀 Train Model", use_container_width=True):
                    with st.spinner(f"Training {model_type} model for {selected_crypto}..."):
                        try:
                            predictor = CryptoPricePredictor()
                            results = predictor.train_all_models(df_features, selected_crypto)
                            
                            if results:
                                st.success("✓ Model trained successfully!")
                                
                                # Display results
                                st.markdown("### 📊 Model Performance")
                                
                                results_df = pd.DataFrame(results).T
                                st.dataframe(results_df.style.highlight_max(axis=0), use_container_width=True)
                                
                                # Find best model
                                best_model = results_df['r2'].idxmax()
                                st.info(f"🏆 Best Model: **{best_model}** (R² = {results_df.loc[best_model, 'r2']:.4f})")
                            else:
                                st.error("Failed to train models")
                        
                        except Exception as e:
                            st.error(f"Error training model: {str(e)}")
                
                # Load and display existing models
                st.markdown("---")
                st.markdown("### 💾 Saved Models")
                
                models_dir = Path("./data/models")
                if models_dir.exists():
                    model_files = list(models_dir.glob(f"{selected_crypto}*.joblib"))
                    if model_files:
                        st.success(f"Found {len(model_files)} saved model(s)")
                        for model_file in model_files:
                            st.text(f"📁 {model_file.name}")
                    else:
                        st.info("No models saved yet for this cryptocurrency")

elif page == "🔗 Correlation":
    st.title("🔗 Correlation Analysis")
    
    if not st.session_state.data_loaded:
        st.warning("⚠️ Please load data first using the sidebar!")
    else:
        df = st.session_state.df
        
        st.markdown("### 📊 Cryptocurrency Correlation Matrix")
        
        # Crypto selector
        selected_cryptos = st.multiselect(
            "Select cryptocurrencies (max 10)",
            options=sorted(df['Crypto'].unique()),
            default=sorted(df['Crypto'].unique())[:5],
            max_selections=10
        )
        
        if selected_cryptos and len(selected_cryptos) > 1:
            # Filter data
            filtered_df = df[df['Crypto'].isin(selected_cryptos)]
            
            # Compute correlation
            try:
                corr_analyzer = CorrelationAnalyzer()
                corr_matrix = corr_analyzer.compute_price_correlation(filtered_df)
                
                # Display heatmap
                fig = go.Figure(data=go.Heatmap(
                    z=corr_matrix.values,
                    x=corr_matrix.columns,
                    y=corr_matrix.index,
                    colorscale='RdYlGn',
                    zmid=0,
                    text=corr_matrix.values,
                    texttemplate='%{text:.2f}',
                    textfont={"size": 10},
                    colorbar=dict(title="Correlation")
                ))
                
                fig.update_layout(
                    title="Price Correlation Heatmap",
                    height=600,
                    template="plotly_white"
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Find highly correlated pairs
                threshold = st.slider("Correlation Threshold", 0.5, 1.0, 0.8, 0.05)
                
                high_corr = corr_analyzer.find_highly_correlated_pairs(corr_matrix, threshold)
                
                if not high_corr.empty:
                    st.markdown(f"### 🔗 Highly Correlated Pairs (|r| ≥ {threshold})")
                    st.dataframe(high_corr, use_container_width=True)
                else:
                    st.info(f"No pairs found with correlation ≥ {threshold}")
            
            except Exception as e:
                st.error(f"Error computing correlation: {str(e)}")
        else:
            st.info("Please select at least 2 cryptocurrencies")

elif page == "🧠 MCP Analytics":
    st.title("🧠 MCP Analytics - AI-Powered Insights")
    
    if not st.session_state.data_loaded:
        st.warning("⚠️ Please load data first using the sidebar!")
    else:
        # Initialize MCP service
        try:
            if 'mcp_service' not in st.session_state:
                with st.spinner("Initializing MCP Analytics..."):
                    st.session_state.mcp_service = MCPFrontendService("./data/raw")
                    st.success("✓ MCP Analytics initialized")
            
            mcp_service = st.session_state.mcp_service
            
            # Check if AI is enabled
            ai_enabled = mcp_service.is_ai_enabled()
            
            if not ai_enabled:
                st.info("ℹ️ AI-powered features require ANTHROPIC_API_KEY. Set it in your .env file to enable advanced insights.")
            
            # Create tabs for different MCP features
            tab1, tab2, tab3, tab4, tab5 = st.tabs([
                "📊 Summary", "📈 Trend Analysis", "🔄 Comparison", 
                "🧠 AI Insights", "💼 Portfolio"
            ])
            
            # TAB 1: CRYPTO SUMMARY via MCP
            with tab1:
                st.markdown("### 📊 Cryptocurrency Summary (MCP)")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    crypto_name = st.selectbox(
                        "Select Cryptocurrency",
                        options=sorted(st.session_state.df['Crypto'].unique()),
                        key="mcp_summary_crypto"
                    )
                
                with col2:
                    period_days = st.slider("Analysis Period (days)", 30, 365, 90, key="mcp_period")
                
                if st.button("🔍 Get Summary", key="get_summary", use_container_width=True):
                    with st.spinner("Fetching data via MCP..."):
                        summary = mcp_service.get_crypto_summary(crypto_name)
                        
                        if 'error' not in summary:
                            st.success("✓ Data retrieved via MCP")
                            
                            # Display metrics
                            col1, col2, col3, col4 = st.columns(4)
                            
                            with col1:
                                st.metric(
                                    "Current Price",
                                    f"${summary['price_stats']['current']:,.2f}"
                                )
                            
                            with col2:
                                st.metric(
                                    "Average Price",
                                    f"${summary['price_stats']['mean']:,.2f}"
                                )
                            
                            with col3:
                                st.metric(
                                    "Total Return",
                                    f"{summary['returns']['total_return']:.2f}%"
                                )
                            
                            with col4:
                                st.metric(
                                    "Daily Volatility",
                                    f"{summary['returns']['daily_std']:.2f}%"
                                )
                            
                            # Detailed stats
                            st.markdown("### 📋 Detailed Statistics")
                            
                            stats_data = {
                                'Metric': ['Min Price', 'Max Price', 'Avg Volume', 'Recent Volume', 'Days Analyzed'],
                                'Value': [
                                    f"${summary['price_stats']['min']:,.2f}",
                                    f"${summary['price_stats']['max']:,.2f}",
                                    f"{summary['volume']['average']:,.0f}",
                                    f"{summary['volume']['recent']:,.0f}",
                                    f"{summary['period']['days']}"
                                ]
                            }
                            
                            st.dataframe(pd.DataFrame(stats_data), use_container_width=True)
                        else:
                            st.error(f"Error: {summary['error']}")
            
            # TAB 2: TREND ANALYSIS via MCP
            with tab2:
                st.markdown("### 📈 Trend Analysis (MCP)")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    crypto_name = st.selectbox(
                        "Select Cryptocurrency",
                        options=sorted(st.session_state.df['Crypto'].unique()),
                        key="mcp_trend_crypto"
                    )
                
                with col2:
                    trend_period = st.slider("Analysis Period (days)", 7, 90, 30, key="trend_period")
                
                if st.button("📊 Analyze Trend", key="analyze_trend", use_container_width=True):
                    with st.spinner("Analyzing trends via MCP..."):
                        trend = mcp_service.analyze_price_trend(crypto_name, trend_period)
                        
                        if 'error' not in trend:
                            st.success("✓ Trend analysis complete")
                            
                            # Trend indicator
                            trend_type = trend['trend']
                            trend_emoji = {
                                'strong_uptrend': '🚀',
                                'uptrend': '📈',
                                'downtrend': '📉',
                                'strong_downtrend': '⚠️'
                            }
                            
                            st.markdown(f"## {trend_emoji.get(trend_type, '📊')} Trend: {trend_type.replace('_', ' ').title()}")
                            
                            # Metrics
                            col1, col2, col3 = st.columns(3)
                            
                            with col1:
                                st.metric(
                                    f"{trend_period}-Day Change",
                                    f"{trend['price_change_pct']:.2f}%"
                                )
                            
                            with col2:
                                st.metric(
                                    "Volatility",
                                    f"{trend['volatility']:.2f}%"
                                )
                            
                            with col3:
                                if trend['momentum']['7day_change'] is not None:
                                    st.metric(
                                        "7-Day Momentum",
                                        f"{trend['momentum']['7day_change']:.2f}%"
                                    )
                            
                            # Trend interpretation
                            st.markdown("### 💡 Interpretation")
                            
                            if trend['price_change_pct'] > 5:
                                st.success("Strong bullish trend detected. Price showing significant upward momentum.")
                            elif trend['price_change_pct'] > 0:
                                st.info("Positive trend. Price moving upward gradually.")
                            elif trend['price_change_pct'] > -5:
                                st.warning("Negative trend. Price showing downward movement.")
                            else:
                                st.error("Strong bearish trend. Significant downward pressure.")
                        else:
                            st.error(f"Error: {trend['error']}")
            
            # TAB 3: COMPARISON via MCP
            with tab3:
                st.markdown("### 🔄 Multi-Crypto Comparison (MCP)")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    compare_cryptos = st.multiselect(
                        "Select Cryptocurrencies (2-5)",
                        options=sorted(st.session_state.df['Crypto'].unique()),
                        default=sorted(st.session_state.df['Crypto'].unique())[:3],
                        max_selections=5,
                        key="mcp_compare"
                    )
                
                with col2:
                    comparison_metric = st.selectbox(
                        "Comparison Metric",
                        options=["returns", "volatility", "volume"],
                        key="compare_metric"
                    )
                
                if len(compare_cryptos) >= 2:
                    if st.button("🔄 Compare", key="compare_btn", use_container_width=True):
                        with st.spinner("Comparing via MCP..."):
                            comparison = mcp_service.compare_cryptocurrencies(
                                compare_cryptos, 
                                comparison_metric
                            )
                            
                            if 'error' not in comparison:
                                st.success("✓ Comparison complete")
                                
                                # Display rankings
                                st.markdown(f"### 🏆 Rankings by {comparison_metric.title()}")
                                
                                rankings_df = pd.DataFrame(comparison['rankings'])
                                rankings_df['rank'] = range(1, len(rankings_df) + 1)
                                rankings_df = rankings_df[['rank', 'crypto', 'value']]
                                rankings_df.columns = ['Rank', 'Cryptocurrency', comparison_metric.title()]
                                
                                st.dataframe(rankings_df, use_container_width=True)
                                
                                # Best and worst
                                col1, col2 = st.columns(2)
                                
                                with col1:
                                    st.success(f"🥇 Best: **{comparison['best']}**")
                                
                                with col2:
                                    st.info(f"📊 Worst: **{comparison['worst']}**")
                                
                                # Visualization
                                fig = go.Figure(data=[
                                    go.Bar(
                                        x=rankings_df['Cryptocurrency'],
                                        y=rankings_df[comparison_metric.title()],
                                        marker_color='steelblue'
                                    )
                                ])
                                
                                fig.update_layout(
                                    title=f"Comparison by {comparison_metric.title()}",
                                    xaxis_title="Cryptocurrency",
                                    yaxis_title=comparison_metric.title(),
                                    height=400,
                                    template="plotly_white"
                                )
                                
                                st.plotly_chart(fig, use_container_width=True)
                            else:
                                st.error(f"Error: {comparison['error']}")
                else:
                    st.info("Please select at least 2 cryptocurrencies to compare")
            
            # TAB 4: AI INSIGHTS
            with tab4:
                st.markdown("### 🧠 AI-Powered Insights")
                
                if not ai_enabled:
                    st.warning("⚠️ AI insights require ANTHROPIC_API_KEY")
                    st.info("""
                    To enable AI-powered insights:
                    1. Get API key from: https://console.anthropic.com/
                    2. Add to .env file: `ANTHROPIC_API_KEY=your-key-here`
                    3. Restart the dashboard
                    """)
                else:
                    crypto_name = st.selectbox(
                        "Select Cryptocurrency",
                        options=sorted(st.session_state.df['Crypto'].unique()),
                        key="ai_crypto"
                    )
                    
                    if st.button("🤖 Generate AI Insights", key="ai_insights", use_container_width=True):
                        with st.spinner("Generating AI-powered insights..."):
                            insights = mcp_service.generate_ai_insights(crypto_name)
                            
                            if 'error' not in insights:
                                st.success("✓ AI insights generated")
                                
                                # Display insights
                                st.markdown("### 💡 AI Analysis")
                                st.info(insights.get('ai_analysis', 'Analysis not available'))
                                
                                # Key metrics
                                if 'key_metrics' in insights:
                                    st.markdown("### 📊 Key Metrics")
                                    metrics = insights['key_metrics']
                                    
                                    col1, col2, col3 = st.columns(3)
                                    
                                    with col1:
                                        st.metric("Current Price", f"${metrics['current_price']:,.2f}")
                                    with col2:
                                        st.metric("Trend", metrics['trend'])
                                    with col3:
                                        st.metric("Volatility", f"{metrics['volatility']:.2f}%")
                            else:
                                st.error(f"Error: {insights.get('message', insights['error'])}")
            
            # TAB 5: PORTFOLIO RECOMMENDATIONS
            with tab5:
                st.markdown("### 💼 AI Portfolio Recommendations")
                
                if not ai_enabled:
                    st.warning("⚠️ Portfolio recommendations require ANTHROPIC_API_KEY")
                    st.info("Enable AI features to use this functionality")
                else:
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        portfolio_cryptos = st.multiselect(
                            "Select Cryptocurrencies",
                            options=sorted(st.session_state.df['Crypto'].unique()),
                            default=sorted(st.session_state.df['Crypto'].unique())[:3],
                            key="portfolio_cryptos"
                        )
                    
                    with col2:
                        risk_tolerance = st.select_slider(
                            "Risk Tolerance",
                            options=["low", "moderate", "high"],
                            value="moderate",
                            key="risk_tolerance"
                        )
                    
                    if len(portfolio_cryptos) >= 2:
                        if st.button("💼 Get Recommendations", key="portfolio_btn", use_container_width=True):
                            with st.spinner("Generating portfolio recommendations..."):
                                recommendations = mcp_service.get_portfolio_recommendation(
                                    portfolio_cryptos,
                                    risk_tolerance
                                )
                                
                                if 'error' not in recommendations:
                                    st.success("✓ Recommendations generated")
                                    
                                    # Display recommendations
                                    st.markdown("### 💡 AI Recommendations")
                                    st.info(recommendations.get('ai_recommendations', 'Recommendations not available'))
                                    
                                    # Rankings
                                    if 'returns_ranking' in recommendations:
                                        col1, col2 = st.columns(2)
                                        
                                        with col1:
                                            st.markdown("#### Returns Ranking")
                                            returns_df = pd.DataFrame(recommendations['returns_ranking'])
                                            st.dataframe(returns_df, use_container_width=True)
                                        
                                        with col2:
                                            st.markdown("#### Volatility Ranking")
                                            vol_df = pd.DataFrame(recommendations['volatility_ranking'])
                                            st.dataframe(vol_df, use_container_width=True)
                                else:
                                    st.error(f"Error: {recommendations.get('message', recommendations['error'])}")
                    else:
                        st.info("Please select at least 2 cryptocurrencies")
            
        except Exception as e:
            st.error(f"Error initializing MCP Analytics: {str(e)}")
            st.info("Make sure all MCP modules are properly configured")

elif page == "⚙️ Settings":
    st.title("⚙️ Settings & Configuration")
    
    st.markdown("### 📁 Data Paths")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.text_input("Raw Data Path", value="./data/raw", disabled=True)
        st.text_input("Processed Data Path", value="./data/processed", disabled=True)
    
    with col2:
        st.text_input("Features Path", value="./data/features", disabled=True)
        st.text_input("Models Path", value="./data/models", disabled=True)
    
    st.markdown("---")
    st.markdown("### 🔧 Pipeline Actions")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("🧹 Clean Data"):
            st.info("Run: `python scripts/cli.py clean`")
    
    with col2:
        if st.button("🔧 Engineer Features"):
            st.info("Run: `python scripts/cli.py engineer`")
    
    with col3:
        if st.button("🤖 Train Models"):
            st.info("Run: `python scripts/cli.py train`")
    
    st.markdown("---")
    st.markdown("### ℹ️ About")
    
    st.markdown("""
    **Cryptocurrency Analytics Platform v1.0.0**
    
    A comprehensive end-to-end data engineering platform for cryptocurrency analysis.
    
    **Features:**
    - Data ingestion and validation
    - Exploratory data analysis
    - Machine learning predictions
    - Correlation analysis
    - Interactive visualizations
    
    **Tech Stack:**
    - Python 3.9+
    - Pandas, NumPy
    - Scikit-learn, XGBoost
    - Streamlit
    - Plotly
    
    **Documentation:** See README.md
    """)

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("**Crypto Analytics Platform v1.0.0**")
st.sidebar.markdown("Built with ❤️ using Streamlit")