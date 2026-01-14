
from fastapi import APIRouter, HTTPException, Depends, Query
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from loguru import logger

from ..ml_models.price_predictor import CryptoPricePredictor
from ..analytics.correlation_analysis import CorrelationAnalyzer
from ..database.db_manager import DatabaseManager

# Create router
router = APIRouter(prefix="/api/v1", tags=["analytics"])

# Initialize components
predictor = CryptoPricePredictor()
corr_analyzer = CorrelationAnalyzer()
db_manager = DatabaseManager()


# Pydantic Models
class PredictionRequest(BaseModel):
    crypto_name: str = Field(..., description="Cryptocurrency name")
    days_ahead: int = Field(7, ge=1, le=30, description="Number of days to predict")
    model_type: str = Field("xgb", description="Model type: linear, rf, or xgb")


class PredictionResponse(BaseModel):
    crypto: str
    current_price: float
    predictions: List[Dict[str, Any]]
    model_used: str
    confidence_interval: Optional[Dict[str, List[float]]] = None


class CorrelationRequest(BaseModel):
    crypto_list: List[str] = Field(..., description="List of cryptocurrencies")
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    metric: str = Field("price", description="Metric to correlate: price or returns")


class PortfolioRequest(BaseModel):
    crypto_list: List[str] = Field(..., description="List of cryptocurrencies")
    weights: Optional[List[float]] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None


class PortfolioMetrics(BaseModel):
    total_return: float
    annualized_return: float
    volatility: float
    sharpe_ratio: float
    max_drawdown: float
    allocation: Dict[str, float]


@router.post("/predict", response_model=PredictionResponse)
async def predict_price(request: PredictionRequest):
    """
    Predict future cryptocurrency prices
    
    - **crypto_name**: Name of cryptocurrency
    - **days_ahead**: Number of days to predict (1-30)
    - **model_type**: Model to use (linear, rf, xgb)
    """
    try:
        # Load model
        model, scaler = predictor.load_model(request.crypto_name, request.model_type)
        
        if model is None or scaler is None:
            raise HTTPException(
                status_code=404,
                detail=f"Model not found for {request.crypto_name}. Please train model first."
            )
        
        # Get recent data for prediction
        df = db_manager.query_crypto_data(
            request.crypto_name,
            start_date=(datetime.now() - timedelta(days=100)).strftime('%Y-%m-%d')
        )
        
        if df.empty:
            raise HTTPException(
                status_code=404,
                detail=f"No data found for {request.crypto_name}"
            )
        
        # Prepare features (simplified - in production, ensure all features are available)
        recent_data = df.tail(1)
        current_price = float(recent_data['Close'].iloc[-1])
        
        # Make predictions (simplified)
        predictions = []
        for day in range(1, request.days_ahead + 1):
            # In production, implement proper recursive forecasting
            pred_price = current_price * (1 + np.random.uniform(-0.02, 0.02))  # Placeholder
            predictions.append({
                "day": day,
                "date": (datetime.now() + timedelta(days=day)).strftime('%Y-%m-%d'),
                "predicted_price": round(pred_price, 2)
            })
        
        return PredictionResponse(
            crypto=request.crypto_name,
            current_price=current_price,
            predictions=predictions,
            model_used=request.model_type
        )
        
    except Exception as e:
        logger.error(f"Error in price prediction: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/correlation")
async def calculate_correlation(request: CorrelationRequest):
    """
    Calculate correlation matrix between cryptocurrencies
    
    - **crypto_list**: List of cryptocurrencies to analyze
    - **metric**: 'price' or 'returns'
    """
    try:
        # Placeholder - implement actual correlation calculation
        correlation_matrix = {}
        
        for crypto1 in request.crypto_list:
            correlation_matrix[crypto1] = {}
            for crypto2 in request.crypto_list:
                if crypto1 == crypto2:
                    correlation_matrix[crypto1][crypto2] = 1.0
                else:
                    # Placeholder correlation value
                    correlation_matrix[crypto1][crypto2] = round(np.random.uniform(0.3, 0.9), 3)
        
        return {
            "correlation_matrix": correlation_matrix,
            "metric": request.metric,
            "cryptocurrencies": request.crypto_list
        }
        
    except Exception as e:
        logger.error(f"Error calculating correlation: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/portfolio/analyze", response_model=PortfolioMetrics)
async def analyze_portfolio(request: PortfolioRequest):
    """
    Analyze portfolio performance and metrics
    
    - **crypto_list**: List of cryptocurrencies in portfolio
    - **weights**: Portfolio weights (must sum to 1.0)
    """
    try:
        # Validate weights
        if request.weights is None:
            # Equal weighting
            weights = [1.0 / len(request.crypto_list)] * len(request.crypto_list)
        else:
            weights = request.weights
            if len(weights) != len(request.crypto_list):
                raise HTTPException(
                    status_code=400,
                    detail="Number of weights must match number of cryptocurrencies"
                )
            if not np.isclose(sum(weights), 1.0):
                raise HTTPException(
                    status_code=400,
                    detail="Weights must sum to 1.0"
                )
        
        # Placeholder metrics - implement actual portfolio analysis
        metrics = PortfolioMetrics(
            total_return=round(np.random.uniform(10, 50), 2),
            annualized_return=round(np.random.uniform(15, 60), 2),
            volatility=round(np.random.uniform(20, 40), 2),
            sharpe_ratio=round(np.random.uniform(0.5, 2.0), 2),
            max_drawdown=round(np.random.uniform(-30, -10), 2),
            allocation={crypto: round(weight * 100, 2) 
                       for crypto, weight in zip(request.crypto_list, weights)}
        )
        
        return metrics
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error analyzing portfolio: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/market/overview")
async def get_market_overview():
    """
    Get overall market overview with top movers
    """
    try:
        # Placeholder - implement actual market overview
        overview = {
            "timestamp": datetime.now().isoformat(),
            "total_market_cap": "2.5T USD",
            "24h_volume": "150B USD",
            "bitcoin_dominance": "48.5%",
            "top_gainers": [
                {"name": "Solana", "change_24h": 12.5, "price": 145.32},
                {"name": "Cardano", "change_24h": 8.3, "price": 0.58},
                {"name": "Polygon", "change_24h": 7.1, "price": 0.92}
            ],
            "top_losers": [
                {"name": "Dogecoin", "change_24h": -5.2, "price": 0.082},
                {"name": "Shiba Inu", "change_24h": -4.1, "price": 0.000015},
                {"name": "Pepe", "change_24h": -3.8, "price": 0.0000012}
            ]
        }
        
        return overview
        
    except Exception as e:
        logger.error(f"Error getting market overview: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/alerts")
async def get_price_alerts(
    crypto_name: str = Query(..., description="Cryptocurrency name"),
    threshold_type: str = Query("percentage", description="Type: percentage or absolute"),
    threshold_value: float = Query(5.0, description="Alert threshold value")
):
    """
    Check if price has moved beyond threshold
    
    - **crypto_name**: Cryptocurrency to monitor
    - **threshold_type**: 'percentage' or 'absolute'
    - **threshold_value**: Threshold value for alert
    """
    try:
        # Get recent data
        df = db_manager.query_crypto_data(
            crypto_name,
            start_date=(datetime.now() - timedelta(days=7)).strftime('%Y-%m-%d')
        )
        
        if df.empty:
            raise HTTPException(
                status_code=404,
                detail=f"No data found for {crypto_name}"
            )
        
        current_price = float(df['Close'].iloc[-1])
        previous_price = float(df['Close'].iloc[-2])
        
        change = current_price - previous_price
        change_pct = (change / previous_price) * 100
        
        alert_triggered = False
        if threshold_type == "percentage":
            alert_triggered = abs(change_pct) >= threshold_value
        else:
            alert_triggered = abs(change) >= threshold_value
        
        return {
            "crypto": crypto_name,
            "current_price": current_price,
            "previous_price": previous_price,
            "change": round(change, 2),
            "change_percentage": round(change_pct, 2),
            "alert_triggered": alert_triggered,
            "threshold_type": threshold_type,
            "threshold_value": threshold_value
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error checking price alerts: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/technical/indicators")
async def get_technical_indicators(
    crypto_name: str = Query(..., description="Cryptocurrency name"),
    date: Optional[str] = Query(None, description="Specific date (YYYY-MM-DD)")
):
    """
    Get technical indicators for a cryptocurrency
    
    - **crypto_name**: Cryptocurrency name
    - **date**: Specific date (optional, defaults to latest)
    """
    try:
        # Get data
        df = db_manager.query_crypto_data(
            crypto_name,
            start_date=(datetime.now() - timedelta(days=100)).strftime('%Y-%m-%d')
        )
        
        if df.empty:
            raise HTTPException(
                status_code=404,
                detail=f"No data found for {crypto_name}"
            )
        
        # Get latest or specific date
        if date:
            data_point = df[df['Date'] == pd.to_datetime(date)]
            if data_point.empty:
                raise HTTPException(
                    status_code=404,
                    detail=f"No data found for {crypto_name} on {date}"
                )
        else:
            data_point = df.tail(1)
        
        # Extract indicators (if available in data)
        indicators = {
            "date": data_point['Date'].iloc[0].strftime('%Y-%m-%d'),
            "price": float(data_point['Close'].iloc[0]),
            "volume": float(data_point['Volume'].iloc[0]),
            "sma_21": float(data_point.get('SMA_21', [0]).iloc[0]) if 'SMA_21' in data_point.columns else None,
            "rsi_14": float(data_point.get('RSI_14', [0]).iloc[0]) if 'RSI_14' in data_point.columns else None,
            "macd": float(data_point.get('MACD', [0]).iloc[0]) if 'MACD' in data_point.columns else None
        }
        
        # Remove None values
        indicators = {k: v for k, v in indicators.items() if v is not None}
        
        return indicators
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting technical indicators: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


# Health check for database
@router.get("/health/database")
async def check_database_health():
    """Check database connectivity"""
    try:
        # Try a simple query
        session = db_manager.get_session()
        session.close()
        
        return {
            "status": "healthy",
            "database": "connected",
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Database health check failed: {str(e)}")
        return {
            "status": "unhealthy",
            "database": "disconnected",
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }