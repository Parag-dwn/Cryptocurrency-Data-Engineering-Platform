from sqlalchemy import Column, Integer, String, Float, DateTime, Index
from sqlalchemy.ext.declarative import declarative_base

Base = declarative_base()

class CryptoPrice(Base):
    """Cryptocurrency price data table"""
    __tablename__ = 'crypto_prices'
    
    id = Column(Integer, primary_key=True, index=True)
    crypto_name = Column(String, nullable=False, index=True)
    date = Column(DateTime, nullable=False, index=True)
    open = Column(Float)
    high = Column(Float)
    low = Column(Float)
    close = Column(Float)
    adj_close = Column(Float)
    volume = Column(Float)
    
    # Composite index for efficient queries
    __table_args__ = (
        Index('idx_crypto_date', 'crypto_name', 'date'),
    )


class CryptoFeatures(Base):
    """Feature-engineered data table"""
    __tablename__ = 'crypto_features'
    
    id = Column(Integer, primary_key=True, index=True)
    crypto_name = Column(String, nullable=False, index=True)
    date = Column(DateTime, nullable=False, index=True)
    close = Column(Float)
    daily_return = Column(Float)
    volatility_7d = Column(Float)
    rsi_14 = Column(Float)
    sma_21 = Column(Float)
    macd = Column(Float)
    
    __table_args__ = (
        Index('idx_features_crypto_date', 'crypto_name', 'date'),
    )

