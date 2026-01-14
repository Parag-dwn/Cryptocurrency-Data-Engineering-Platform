from typing import Dict, List, Any
import json
from loguru import logger
import pandas as pd
from datetime import datetime

class MCPServer:
    """MCP Server for cryptocurrency analytics"""
    
    def __init__(self, data_loader, analyzer):
        self.data_loader = data_loader
        self.analyzer = analyzer
        self.tools = self._register_tools()
    
    def _register_tools(self) -> Dict[str, Dict]:
        """Register available tools for MCP"""
        return {
            "get_crypto_summary": {
                "description": "Get summary statistics for a cryptocurrency",
                "parameters": {
                    "crypto_name": "Name of cryptocurrency",
                    "start_date": "Start date (optional)",
                    "end_date": "End date (optional)"
                },
                "handler": self.get_crypto_summary
            },
            "analyze_price_trend": {
                "description": "Analyze price trends for a cryptocurrency",
                "parameters": {
                    "crypto_name": "Name of cryptocurrency",
                    "period": "Analysis period in days"
                },
                "handler": self.analyze_price_trend
            },
            "compare_cryptos": {
                "description": "Compare multiple cryptocurrencies",
                "parameters": {
                    "crypto_list": "List of cryptocurrency names",
                    "metric": "Metric to compare (returns, volatility, volume)"
                },
                "handler": self.compare_cryptos
            },
            "get_correlation": {
                "description": "Get correlation between cryptocurrencies",
                "parameters": {
                    "crypto1": "First cryptocurrency",
                    "crypto2": "Second cryptocurrency"
                },
                "handler": self.get_correlation
            },
            "predict_price": {
                "description": "Predict future price for a cryptocurrency",
                "parameters": {
                    "crypto_name": "Name of cryptocurrency",
                    "days_ahead": "Number of days to predict"
                },
                "handler": self.predict_price
            }
        }
    
    def get_crypto_summary(self, crypto_name: str, 
                          start_date: str = None, 
                          end_date: str = None) -> Dict:
        """Get comprehensive summary for a cryptocurrency"""
        try:
            df = self.data_loader.load_single_crypto(f"{crypto_name.lower()}.csv")
            
            if df is None:
                return {"error": f"Data not found for {crypto_name}"}
            
            # Filter by date if provided
            if start_date:
                df = df[df['Date'] >= pd.to_datetime(start_date)]
            if end_date:
                df = df[df['Date'] <= pd.to_datetime(end_date)]
            
            summary = {
                "crypto": crypto_name,
                "period": {
                    "start": str(df['Date'].min()),
                    "end": str(df['Date'].max()),
                    "days": len(df)
                },
                "price_stats": {
                    "current": float(df['Close'].iloc[-1]),
                    "min": float(df['Close'].min()),
                    "max": float(df['Close'].max()),
                    "mean": float(df['Close'].mean()),
                    "std": float(df['Close'].std())
                },
                "returns": {
                    "daily_mean": float(df['Close'].pct_change().mean() * 100),
                    "daily_std": float(df['Close'].pct_change().std() * 100),
                    "total_return": float((df['Close'].iloc[-1] / df['Close'].iloc[0] - 1) * 100)
                },
                "volume": {
                    "average": float(df['Volume'].mean()),
                    "recent": float(df['Volume'].iloc[-7:].mean())
                }
            }
            
            return summary
            
        except Exception as e:
            logger.error(f"Error in get_crypto_summary: {str(e)}")
            return {"error": str(e)}
    
    def analyze_price_trend(self, crypto_name: str, period: int = 30) -> Dict:
        """Analyze price trends"""
        try:
            df = self.data_loader.load_single_crypto(f"{crypto_name.lower()}.csv")
            
            if df is None:
                return {"error": f"Data not found for {crypto_name}"}
            
            recent_data = df.tail(period)
            
            # Calculate trend metrics
            price_change = (recent_data['Close'].iloc[-1] / recent_data['Close'].iloc[0] - 1) * 100
            
            # Simple trend direction
            if price_change > 5:
                trend = "strong_uptrend"
            elif price_change > 0:
                trend = "uptrend"
            elif price_change > -5:
                trend = "downtrend"
            else:
                trend = "strong_downtrend"
            
            analysis = {
                "crypto": crypto_name,
                "period_days": period,
                "trend": trend,
                "price_change_pct": float(price_change),
                "volatility": float(recent_data['Close'].pct_change().std() * 100),
                "momentum": {
                    "7day_change": float((recent_data['Close'].iloc[-1] / recent_data['Close'].iloc[-7] - 1) * 100) if len(recent_data) >= 7 else None,
                    "14day_change": float((recent_data['Close'].iloc[-1] / recent_data['Close'].iloc[-14] - 1) * 100) if len(recent_data) >= 14 else None
                }
            }
            
            return analysis
            
        except Exception as e:
            logger.error(f"Error in analyze_price_trend: {str(e)}")
            return {"error": str(e)}
    
    def compare_cryptos(self, crypto_list: List[str], metric: str = "returns") -> Dict:
        """Compare multiple cryptocurrencies"""
        try:
            comparisons = {}
            
            for crypto in crypto_list:
                summary = self.get_crypto_summary(crypto)
                if "error" not in summary:
                    if metric == "returns":
                        comparisons[crypto] = summary["returns"]["total_return"]
                    elif metric == "volatility":
                        comparisons[crypto] = summary["returns"]["daily_std"]
                    elif metric == "volume":
                        comparisons[crypto] = summary["volume"]["average"]
            
            # Rank cryptos
            sorted_cryptos = sorted(comparisons.items(), key=lambda x: x[1], reverse=True)
            
            return {
                "metric": metric,
                "rankings": [{"crypto": k, "value": v} for k, v in sorted_cryptos],
                "best": sorted_cryptos[0][0] if sorted_cryptos else None,
                "worst": sorted_cryptos[-1][0] if sorted_cryptos else None
            }
            
        except Exception as e:
            logger.error(f"Error in compare_cryptos: {str(e)}")
            return {"error": str(e)}
    
    def get_correlation(self, crypto1: str, crypto2: str) -> Dict:
        """Get correlation between two cryptocurrencies"""
        try:
            # Load data for both cryptos
            df1 = self.data_loader.load_single_crypto(f"{crypto1.lower()}.csv")
            df2 = self.data_loader.load_single_crypto(f"{crypto2.lower()}.csv")
            
            if df1 is None or df2 is None:
                return {"error": f"Data not found for {crypto1} or {crypto2}"}
            
            # Align dates and calculate correlation
            df1 = df1.set_index('Date')[['Close']].rename(columns={'Close': crypto1})
            df2 = df2.set_index('Date')[['Close']].rename(columns={'Close': crypto2})
            
            combined = pd.concat([df1, df2], axis=1).dropna()
            
            if len(combined) < 30:
                return {"error": "Insufficient overlapping data for correlation analysis"}
            
            correlation = combined.corr().iloc[0, 1]
            
            return {
                "crypto1": crypto1,
                "crypto2": crypto2,
                "correlation": float(correlation),
                "correlation_strength": self._interpret_correlation(correlation),
                "data_points": len(combined),
                "date_range": {
                    "start": str(combined.index.min()),
                    "end": str(combined.index.max())
                }
            }
            
        except Exception as e:
            logger.error(f"Error in get_correlation: {str(e)}")
            return {"error": str(e)}
    
    def predict_price(self, crypto_name: str, days_ahead: int = 7) -> Dict:
        """Predict future price for a cryptocurrency"""
        try:
            df = self.data_loader.load_single_crypto(f"{crypto_name.lower()}.csv")
            
            if df is None:
                return {"error": f"Data not found for {crypto_name}"}
            
            # Simple prediction using recent trend
            recent_data = df.tail(30)  # Last 30 days
            
            if len(recent_data) < 7:
                return {"error": "Insufficient data for prediction"}
            
            # Calculate trend
            prices = recent_data['Close'].values
            trend = (prices[-1] - prices[0]) / len(prices)  # Daily change
            
            current_price = float(recent_data['Close'].iloc[-1])
            predicted_price = current_price + (trend * days_ahead)
            
            confidence = min(0.8, len(recent_data) / 100)  # Simple confidence based on data size
            
            return {
                "crypto": crypto_name,
                "current_price": current_price,
                "predicted_price": float(predicted_price),
                "price_change": float(predicted_price - current_price),
                "change_percentage": float(((predicted_price / current_price) - 1) * 100),
                "days_ahead": days_ahead,
                "confidence": confidence,
                "method": "linear_trend",
                "based_on_days": len(recent_data)
            }
            
        except Exception as e:
            logger.error(f"Error in predict_price: {str(e)}")
            return {"error": str(e)}
    
    def _interpret_correlation(self, corr: float) -> str:
        """Interpret correlation coefficient"""
        abs_corr = abs(corr)
        if abs_corr >= 0.8:
            strength = "very_strong"
        elif abs_corr >= 0.6:
            strength = "strong"
        elif abs_corr >= 0.4:
            strength = "moderate"
        elif abs_corr >= 0.2:
            strength = "weak"
        else:
            strength = "very_weak"
        
        direction = "positive" if corr > 0 else "negative"
        return f"{strength}_{direction}"
    
    def handle_request(self, tool_name: str, parameters: Dict) -> Dict:
        """Handle MCP tool request"""
        if tool_name not in self.tools:
            return {"error": f"Tool '{tool_name}' not found"}
        
        tool = self.tools[tool_name]
        handler = tool["handler"]
        
        try:
            result = handler(**parameters)
            return {
                "tool": tool_name,
                "status": "success",
                "result": result
            }
        except Exception as e:
            logger.error(f"Error handling request for {tool_name}: {str(e)}")
            return {
                "tool": tool_name,
                "status": "error",
                "error": str(e)
            }