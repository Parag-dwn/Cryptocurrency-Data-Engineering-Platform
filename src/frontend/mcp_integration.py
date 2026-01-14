
import pandas as pd
from typing import Dict, List, Optional, Any
from loguru import logger
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.mcp_integration.mcp_server import MCPServer
from src.mcp_integration.agentic_analytics import AgenticAnalytics
from src.data_ingestion.data_loader import CryptoDataLoader


class MCPFrontendService:
    """Service layer for MCP analytics in frontend"""
    
    def __init__(self, data_path: str = "./data/raw"):
        """
        Initialize MCP Frontend Service
        
        Args:
            data_path: Path to data directory
        """
        self.data_loader = CryptoDataLoader(data_path)
        self.mcp_server = None
        self.agentic_analytics = None
        self._initialize_mcp()
        
    def _initialize_mcp(self):
        """Initialize MCP server and agentic analytics"""
        try:
            self.mcp_server = MCPServer(self.data_loader, None)
            self.agentic_analytics = AgenticAnalytics(self.mcp_server)
            logger.info("✓ MCP services initialized")
        except Exception as e:
            logger.error(f"Error initializing MCP: {str(e)}")
    
    def get_crypto_summary(self, crypto_name: str, 
                          start_date: str = None, 
                          end_date: str = None) -> Dict:
        """
        Get comprehensive crypto summary via MCP
        
        Args:
            crypto_name: Cryptocurrency name
            start_date: Start date (optional)
            end_date: End date (optional)
            
        Returns:
            Dictionary with summary data
        """
        try:
            result = self.mcp_server.handle_request(
                "get_crypto_summary",
                {
                    "crypto_name": crypto_name,
                    "start_date": start_date,
                    "end_date": end_date
                }
            )
            
            if result['status'] == 'success':
                return result['result']
            else:
                return {'error': result.get('error', 'Unknown error')}
                
        except Exception as e:
            logger.error(f"Error in get_crypto_summary: {str(e)}")
            return {'error': str(e)}
    
    def analyze_price_trend(self, crypto_name: str, period: int = 30) -> Dict:
        """
        Analyze price trends via MCP
        
        Args:
            crypto_name: Cryptocurrency name
            period: Analysis period in days
            
        Returns:
            Dictionary with trend analysis
        """
        try:
            result = self.mcp_server.handle_request(
                "analyze_price_trend",
                {
                    "crypto_name": crypto_name,
                    "period": period
                }
            )
            
            if result['status'] == 'success':
                return result['result']
            else:
                return {'error': result.get('error', 'Unknown error')}
                
        except Exception as e:
            logger.error(f"Error in analyze_price_trend: {str(e)}")
            return {'error': str(e)}
    
    def compare_cryptocurrencies(self, crypto_list: List[str], 
                                metric: str = "returns") -> Dict:
        """
        Compare multiple cryptocurrencies via MCP
        
        Args:
            crypto_list: List of cryptocurrency names
            metric: Metric to compare (returns, volatility, volume)
            
        Returns:
            Dictionary with comparison results
        """
        try:
            result = self.mcp_server.handle_request(
                "compare_cryptos",
                {
                    "crypto_list": crypto_list,
                    "metric": metric
                }
            )
            
            if result['status'] == 'success':
                return result['result']
            else:
                return {'error': result.get('error', 'Unknown error')}
                
        except Exception as e:
            logger.error(f"Error in compare_cryptocurrencies: {str(e)}")
            return {'error': str(e)}
    
    def get_correlation_analysis(self, crypto1: str, crypto2: str) -> Dict:
        """
        Get correlation between two cryptocurrencies
        
        Args:
            crypto1: First cryptocurrency
            crypto2: Second cryptocurrency
            
        Returns:
            Dictionary with correlation data
        """
        try:
            result = self.mcp_server.handle_request(
                "get_correlation",
                {
                    "crypto1": crypto1,
                    "crypto2": crypto2
                }
            )
            
            if result['status'] == 'success':
                return result['result']
            else:
                return {'error': result.get('error', 'Unknown error')}
                
        except Exception as e:
            logger.error(f"Error in get_correlation_analysis: {str(e)}")
            return {'error': str(e)}
    
    def generate_ai_insights(self, crypto_name: str) -> Dict:
        """
        Generate AI-powered insights using Agentic Analytics
        
        Args:
            crypto_name: Cryptocurrency name
            
        Returns:
            Dictionary with AI-generated insights
        """
        if not self.agentic_analytics.enabled:
            return {
                'error': 'Agentic Analytics not enabled',
                'message': 'Set ANTHROPIC_API_KEY in .env to enable AI insights'
            }
        
        try:
            insights = self.agentic_analytics.generate_insights(crypto_name)
            return insights
        except Exception as e:
            logger.error(f"Error generating AI insights: {str(e)}")
            return {'error': str(e)}
    
    def get_portfolio_recommendation(self, crypto_list: List[str],
                                    risk_tolerance: str = "moderate") -> Dict:
        """
        Get AI-powered portfolio recommendations
        
        Args:
            crypto_list: List of cryptocurrencies to consider
            risk_tolerance: Risk tolerance level (low, moderate, high)
            
        Returns:
            Dictionary with portfolio recommendations
        """
        if not self.agentic_analytics.enabled:
            return {
                'error': 'Agentic Analytics not enabled',
                'message': 'Set ANTHROPIC_API_KEY in .env to enable AI recommendations'
            }
        
        try:
            recommendations = self.agentic_analytics.recommend_portfolio(
                crypto_list,
                risk_tolerance
            )
            return recommendations
        except Exception as e:
            logger.error(f"Error getting portfolio recommendations: {str(e)}")
            return {'error': str(e)}
    
    def get_available_tools(self) -> List[str]:
        """Get list of available MCP tools"""
        if self.mcp_server:
            return list(self.mcp_server.tools.keys())
        return []
    
    def is_ai_enabled(self) -> bool:
        """Check if AI features are enabled"""
        return self.agentic_analytics.enabled if self.agentic_analytics else False
