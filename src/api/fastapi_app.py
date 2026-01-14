from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.mcp_integration.mcp_server import MCPServer
from src.data_ingestion.data_loader import CryptoDataLoader
from src.analytics.time_series_analysis import TimeSeriesAnalyzer
from loguru import logger

# Initialize FastAPI app
app = FastAPI(
    title="Crypto Analytics API",
    description="End-to-end cryptocurrency data analytics platform",
    version="1.0.0"
)

# Initialize components
data_loader = CryptoDataLoader("./data/raw")
ts_analyzer = TimeSeriesAnalyzer()
mcp_server = MCPServer(data_loader, ts_analyzer)

# Pydantic models
class CryptoSummaryRequest(BaseModel):
    crypto_name: str
    start_date: Optional[str] = None
    end_date: Optional[str] = None

class TrendAnalysisRequest(BaseModel):
    crypto_name: str
    period: int = 30

class ComparisonRequest(BaseModel):
    crypto_list: List[str]
    metric: str = "returns"

class PredictionRequest(BaseModel):
    crypto_name: str
    days_ahead: int = 7


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Crypto Analytics API",
        "version": "1.0.0",
        "endpoints": {
            "summary": "/api/summary",
            "trend": "/api/trend",
            "compare": "/api/compare",
            "health": "/health"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat()
    }


@app.post("/api/summary")
async def get_crypto_summary(request: CryptoSummaryRequest):
    """Get comprehensive summary for a cryptocurrency"""
    try:
        result = mcp_server.handle_request(
            "get_crypto_summary",
            {
                "crypto_name": request.crypto_name,
                "start_date": request.start_date,
                "end_date": request.end_date
            }
        )
        
        if result["status"] == "error":
            raise HTTPException(status_code=404, detail=result["error"])
        
        return result["result"]
        
    except Exception as e:
        logger.error(f"Error in get_crypto_summary: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/trend")
async def analyze_trend(request: TrendAnalysisRequest):
    """Analyze price trends for a cryptocurrency"""
    try:
        result = mcp_server.handle_request(
            "analyze_price_trend",
            {
                "crypto_name": request.crypto_name,
                "period": request.period
            }
        )
        
        if result["status"] == "error":
            raise HTTPException(status_code=404, detail=result["error"])
        
        return result["result"]
        
    except Exception as e:
        logger.error(f"Error in analyze_trend: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/compare")
async def compare_cryptos(request: ComparisonRequest):
    """Compare multiple cryptocurrencies"""
    try:
        result = mcp_server.handle_request(
            "compare_cryptos",
            {
                "crypto_list": request.crypto_list,
                "metric": request.metric
            }
        )
        
        if result["status"] == "error":
            raise HTTPException(status_code=404, detail=result["error"])
        
        return result["result"]
        
    except Exception as e:
        logger.error(f"Error in compare_cryptos: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/cryptos")
async def list_cryptos():
    """List all available cryptocurrencies"""
    try:
        df = data_loader.load_all_cryptos()
        
        if df.empty:
            raise HTTPException(status_code=404, detail="No data available")
        
        cryptos = df['Crypto'].unique().tolist()
        
        return {
            "count": len(cryptos),
            "cryptocurrencies": cryptos
        }
        
    except Exception as e:
        logger.error(f"Error in list_cryptos: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/crypto/{crypto_name}/history")
async def get_price_history(
    crypto_name: str,
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None),
    limit: int = Query(100, ge=1, le=1000)
):
    """Get historical price data for a cryptocurrency"""
    try:
        df = data_loader.load_single_crypto(f"{crypto_name.lower()}.csv")
        
        if df is None:
            raise HTTPException(status_code=404, detail=f"Data not found for {crypto_name}")
        
        # Filter by date
        if start_date:
            df = df[df['Date'] >= pd.to_datetime(start_date)]
        if end_date:
            df = df[df['Date'] <= pd.to_datetime(end_date)]
        
        # Limit results
        df = df.tail(limit)
        
        # Convert to dict
        data = df.to_dict(orient='records')
        
        return {
            "crypto": crypto_name,
            "count": len(data),
            "data": data
        }
        
    except Exception as e:
        logger.error(f"Error in get_price_history: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)