from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session
from loguru import logger
from typing import List
import pandas as pd
from pathlib import Path

from .schema import Base, CryptoPrice, CryptoFeatures

class DatabaseManager:
    """Database management for cryptocurrency data"""
    
    def __init__(self, db_url: str = None):
        if db_url is None:
            # Default to SQLite
            db_path = Path("./data/crypto_analytics.db")
            db_path.parent.mkdir(parents=True, exist_ok=True)
            db_url = f"sqlite:///{db_path}"
        
        self.engine = create_engine(db_url, echo=False)
        self.SessionLocal = sessionmaker(bind=self.engine)
        
        # Create tables
        Base.metadata.create_all(bind=self.engine)
        logger.info(f"Database initialized: {db_url}")
    
    def get_session(self) -> Session:
        """Get database session"""
        return self.SessionLocal()
    
    def insert_price_data(self, df: pd.DataFrame):
        """Insert price data from DataFrame"""
        session = self.get_session()
        
        try:
            records = []
            for _, row in df.iterrows():
                record = CryptoPrice(
                    crypto_name=row['Crypto'],
                    date=row['Date'],
                    open=float(row['Open']),
                    high=float(row['High']),
                    low=float(row['Low']),
                    close=float(row['Close']),
                    adj_close=float(row['Adj Close']),
                    volume=float(row['Volume'])
                )
                records.append(record)
            
            session.bulk_save_objects(records)
            session.commit()
            logger.info(f"Inserted {len(records)} price records")
            
        except Exception as e:
            session.rollback()
            logger.error(f"Error inserting price data: {str(e)}")
            raise
        finally:
            session.close()
    
    def insert_feature_data(self, df: pd.DataFrame):
        """Insert feature-engineered data"""
        session = self.get_session()
        
        try:
            records = []
            for _, row in df.iterrows():
                record = CryptoFeatures(
                    crypto_name=row['Crypto'],
                    date=row['Date'],
                    close=float(row['Close']),
                    daily_return=float(row.get('Daily_Return', 0)),
                    volatility_7d=float(row.get('Volatility_7', 0)),
                    rsi_14=float(row.get('RSI_14', 0)),
                    sma_21=float(row.get('SMA_21', 0)),
                    macd=float(row.get('MACD', 0))
                )
                records.append(record)
            
            session.bulk_save_objects(records)
            session.commit()
            logger.info(f"Inserted {len(records)} feature records")
            
        except Exception as e:
            session.rollback()
            logger.error(f"Error inserting feature data: {str(e)}")
            raise
        finally:
            session.close()
    
    def query_crypto_data(self, crypto_name: str, 
                         start_date: str = None, 
                         end_date: str = None) -> pd.DataFrame:
        """Query cryptocurrency data"""
        session = self.get_session()
        
        try:
            query = session.query(CryptoPrice).filter(
                CryptoPrice.crypto_name == crypto_name
            )
            
            if start_date:
                query = query.filter(CryptoPrice.date >= start_date)
            if end_date:
                query = query.filter(CryptoPrice.date <= end_date)
            
            results = query.all()
            
            if not results:
                return pd.DataFrame()
            
            data = [{
                'Date': r.date,
                'Crypto': r.crypto_name,
                'Open': r.open,
                'High': r.high,
                'Low': r.low,
                'Close': r.close,
                'Volume': r.volume
            } for r in results]
            
            return pd.DataFrame(data)
            
        finally:
            session.close()
