CREATE TABLE IF NOT EXISTS crypto_prices (
    crypto_name VARCHAR NOT NULL,
    date TIMESTAMP NOT NULL,
    open DOUBLE,
    high DOUBLE,
    low DOUBLE,
    close DOUBLE,
    adj_close DOUBLE,
    volume DOUBLE
);

CREATE TABLE IF NOT EXISTS crypto_features (
    crypto_name VARCHAR NOT NULL,
    date TIMESTAMP NOT NULL,
    close DOUBLE,
    daily_return DOUBLE,
    volatility_7d DOUBLE,
    rsi_14 DOUBLE,
    sma_21 DOUBLE,
    macd DOUBLE
);

-- Optional indexes (DuckDB supports them experimentally)
CREATE INDEX IF NOT EXISTS idx_crypto_date
ON crypto_prices (crypto_name, date);

CREATE INDEX IF NOT EXISTS idx_features_crypto_date
ON crypto_features (crypto_name, date);
