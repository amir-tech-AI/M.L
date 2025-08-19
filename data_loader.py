import yfinance as yf
import pandas as pd
import os
import logging
import ccxt
from datetime import datetime, timedelta
from tenacity import retry, stop_after_attempt, wait_exponential
from config import load_config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Define timeframe mappings for yfinance and ccxt
timeframe_map = {
    '1m': {'yfinance': '1m', 'ccxt': '1m', 'period': '7d'},
    '2m': {'yfinance': '2m', 'ccxt': '2m', 'period': '60d'},
    '5m': {'yfinance': '5m', 'ccxt': '5m', 'period': '60d'},
    '15m': {'yfinance': '15m', 'ccxt': '15m', 'period': '60d'},
    '30m': {'yfinance': '30m', 'ccxt': '30m', 'period': '60d'},
    '60m': {'yfinance': '60m', 'ccxt': '1h', 'period': '60d'},
    '90m': {'yfinance': '90m', 'ccxt': '90m', 'period': '60d'},
    '1h': {'yfinance': '1h', 'ccxt': '1h', 'period': '60d'},
    '4h': {'yfinance': '4h', 'ccxt': '4h', 'period': 'max'},
    '1d': {'yfinance': '1d', 'ccxt': '1d', 'period': 'max'},
    '1wk': {'yfinance': '1wk', 'ccxt': '1w', 'period': 'max'}
}

def load_data(ticker, timeframe, source='yfinance', exchange_name=None, cache_dir='data_cache'):
    """
    Load historical OHLCV data for a given ticker and timeframe.
    
    Args:
        ticker (str): Trading symbol (e.g., BTC/USDT).
        timeframe (str): Timeframe (e.g., 15m, 1h, 10m).
        source (str): Data source ('yfinance' or 'ccxt').
        exchange_name (str): Exchange name for ccxt (e.g., 'binance').
        cache_dir (str): Directory for caching data.
    
    Returns:
        pd.DataFrame: OHLCV data.
    
    Raises:
        ValueError: If timeframe, ticker, or data is invalid.
    """
    logger.info(f"Loading data for {ticker} with timeframe {timeframe} from {source}")
    
    config = load_config()
    valid_symbols = config.get('valid_symbols', ['BTC/USDT', 'ETH/USDT', 'XRP/USDT', 'LTC/USDT', 'BCH/USDT', 'FLOKI/USDT', 'DOGE/USDT'])
    
    # Check if timeframe is custom (e.g., 10m)
    is_custom_timeframe = timeframe not in timeframe_map
    base_timeframe = '1m' if is_custom_timeframe else timeframe
    
    if is_custom_timeframe and not timeframe.endswith('m'):
        raise ValueError(f"Custom timeframe {timeframe} not supported. Use format like '10m'.")
    
    if ticker.upper() not in valid_symbols:
        logger.warning(f"{ticker} may not be supported. Suggested symbols: {valid_symbols}")
    
    cache_file = os.path.join(cache_dir, f"{ticker.replace('/', '_')}_{timeframe}.parquet")
    if os.path.exists(cache_file):
        df = pd.read_parquet(cache_file)
        logger.info(f"Loaded cached data from {cache_file}")
        return validate_data(df)
    
    if source == 'yfinance':
        df = load_yfinance_data(ticker, base_timeframe)
    elif source == 'ccxt':
        if not exchange_name:
            raise ValueError("Exchange name must be specified for ccxt data source")
        df = load_ccxt_data(ticker, base_timeframe, exchange_name.strip())
    else:
        raise ValueError("Invalid data source")
    
    # Resample for custom timeframes
    if is_custom_timeframe:
        try:
            minutes = int(timeframe[:-1])
            df = df.resample(f'{minutes}T').agg({
                'Open': 'first',
                'High': 'max',
                'Low': 'min',
                'Close': 'last',
                'Volume': 'sum'
            }).dropna()
            logger.info(f"Resampled data to {timeframe}")
        except ValueError:
            raise ValueError(f"Invalid custom timeframe format: {timeframe}")
    
    df = clean_data(df)
    df = validate_data(df)
    
    os.makedirs(cache_dir, exist_ok=True)
    df.to_parquet(cache_file)
    logger.info(f"Saved data to {cache_file}")
    
    logger.info(f"Data shape: {df.shape}, Columns: {df.columns.tolist()}, Range: {df.index[0]} to {df.index[-1]}")
    return df

@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
def load_yfinance_data(ticker, timeframe):
    """
    Load data from yfinance with retry mechanism.
    
    Args:
        ticker (str): Trading symbol.
        timeframe (str): Timeframe.
    
    Returns:
        pd.DataFrame: OHLCV data.
    """
    period = timeframe_map.get(timeframe, {}).get('period', 'max')
    
    data = yf.download(ticker.upper(), interval=timeframe_map[timeframe]['yfinance'], period=period, auto_adjust=False)
    if data.empty:
        raise ValueError(f"No data returned for {ticker} with timeframe {timeframe}")
    
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    
    return data

@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
def load_ccxt_data(ticker, timeframe, exchange_name):
    """
    Load data from ccxt exchange.
    
    Args:
        ticker (str): Trading symbol (e.g., BTC/USDT).
        timeframe (str): Timeframe.
        exchange_name (str): Exchange name (e.g., binance).
    
    Returns:
        pd.DataFrame: OHLCV data.
    """
    config = load_config()
    limit = config['defaults'].get('max_candles', 10000)
    
    exchange = getattr(ccxt, exchange_name.lower())()
    symbol = ticker.replace('-', '/')
    tf_map = timeframe_map.get(timeframe, {})
    if not tf_map:
        raise ValueError(f"Timeframe {timeframe} not supported by ccxt")
    
    ohlcv = exchange.fetch_ohlcv(symbol, timeframe=tf_map['ccxt'], limit=limit)
    df = pd.DataFrame(ohlcv, columns=['timestamp', 'Open', 'High', 'Low', 'Close', 'Volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df.set_index('timestamp', inplace=True)
    return df

def clean_data(df):
    """
    Fill missing values and remove outliers.
    
    Args:
        df (pd.DataFrame): Input DataFrame.
    
    Returns:
        pd.DataFrame: Cleaned DataFrame.
    """
    df = df.fillna(method='ffill').fillna(method='bfill')
    for col in ['Open', 'High', 'Low', 'Close']:
        mean, std = df[col].mean(), df[col].std()
        df = df[(df[col] > mean - 5 * std) & (df[col] < mean + 5 * std)]
    return df

def validate_data(df):
    """
    Validate DataFrame for negative or invalid values.
    
    Args:
        df (pd.DataFrame): Input DataFrame.
    
    Returns:
        pd.DataFrame: Validated DataFrame.
    
    Raises:
        ValueError: If data contains invalid values.
    """
    if df.empty:
        raise ValueError("DataFrame is empty")
    if (df[['Open', 'High', 'Low', 'Close']] <= 0).any().any():
        raise ValueError("Negative or zero prices detected")
    if (df['Volume'] < 0).any():
        raise ValueError("Negative volume detected")
    return df