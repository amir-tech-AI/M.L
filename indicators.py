import talib
import pandas as pd
import numpy as np

def safe_array_conversion(series, name):
    """Safely convert pandas series to TA-Lib compatible float64 array."""
    try:
        # Convert to float64 and handle any issues
        arr = series.astype(np.float64).to_numpy().flatten()
        
        # Replace inf with nan, then forward fill
        arr = np.where(np.isinf(arr), np.nan, arr)
        
        # Check for remaining issues
        if np.all(np.isnan(arr)):
            raise ValueError(f"All values in {name} are NaN after cleaning")
        
        # Forward fill NaN values
        mask = np.isnan(arr)
        if np.any(mask):
            # Simple forward fill
            for i in range(1, len(arr)):
                if mask[i] and not mask[i-1]:
                    arr[i] = arr[i-1]
        
        return arr
    except Exception as e:
        raise ValueError(f"Error converting {name} to TA-Lib format: {str(e)}")

def add_indicators(df):
    """
    Add a streamlined set of technical indicators from all five categories.
    
    Args:
        df (pd.DataFrame): Input DataFrame with OHLCV data.
    
    Returns:
        pd.DataFrame: DataFrame with added indicators.
    
    Raises:
        ValueError: If required columns are missing or data is invalid.
    """
    # Validate required columns
    required_columns = ['Close', 'High', 'Low', 'Volume']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    
    if df.empty:
        raise ValueError("DataFrame is empty")
    
    close = safe_array_conversion(df['Close'], 'Close')
    high = safe_array_conversion(df['High'], 'High') 
    low = safe_array_conversion(df['Low'], 'Low')
    volume = safe_array_conversion(df['Volume'], 'Volume')

    if np.any(np.isnan(close)) or np.any(np.isinf(close)):
        raise ValueError("Close column contains NaN or infinite values")
    if np.any(np.isnan(high)) or np.any(np.isinf(high)):
        raise ValueError("High column contains NaN or infinite values")
    if np.any(np.isnan(low)) or np.any(np.isinf(low)):
        raise ValueError("Low column contains NaN or infinite values")
    if np.any(np.isnan(volume)) or np.any(np.isinf(volume)):
        raise ValueError("Volume column contains NaN or infinite values")

    # Trend Indicators
    df['EMA50'] = talib.EMA(close, timeperiod=50)
    df['EMA200'] = talib.EMA(close, timeperiod=200)
    
    def supertrend(df, period=10, multiplier=3):
        hl2 = (df['High'] + df['Low']) / 2
        atr = talib.ATR(high, low, close, timeperiod=period)
        upper_band = hl2 + (multiplier * atr)
        lower_band = hl2 - (multiplier * atr)
        supertrend = pd.Series(index=df.index, dtype=float)
        trend = pd.Series(index=df.index, dtype=int)
        
        supertrend.iloc[0] = hl2.iloc[0]
        trend.iloc[0] = 1
        for i in range(1, len(df)):
            if df['Close'].iloc[i-1] > supertrend.iloc[i-1]:
                supertrend.iloc[i] = lower_band.iloc[i]
                trend.iloc[i] = 1  # Uptrend
            else:
                supertrend.iloc[i] = upper_band.iloc[i]
                trend.iloc[i] = -1  # Downtrend
            if df['Close'].iloc[i] > supertrend.iloc[i]:
                supertrend.iloc[i] = lower_band.iloc[i]
                trend.iloc[i] = 1
            elif df['Close'].iloc[i] < supertrend.iloc[i]:
                supertrend.iloc[i] = upper_band.iloc[i]
                trend.iloc[i] = -1
        
        df['Supertrend'] = supertrend
        df['Supertrend_Trend'] = trend
        return df
    
    df = supertrend(df)

    # Momentum Indicators
    macd, macdsignal, _ = talib.MACD(close, fastperiod=12, slowperiod=26, signalperiod=9)
    df['MACD'] = macd
    df['MACD_SIGNAL'] = macdsignal
    df['RSI'] = talib.RSI(close, timeperiod=14)

    # Volatility Indicator
    df['ATR'] = talib.ATR(high, low, close, timeperiod=14)

    # Volume Indicators
    def vwap(df):
        typical_price = (df['High'] + df['Low'] + df['Close']) / 3
        volume_sum = df['Volume'].cumsum()
        price_volume = (typical_price * df['Volume']).cumsum()
        df['VWAP'] = price_volume / volume_sum
        return df
    
    df = vwap(df)
    df['OBV'] = talib.OBV(close, volume)

    # Support/Resistance Indicator
    def pivot_points(df):
        df['Pivot'] = (df['High'].shift(1) + df['Low'].shift(1) + df['Close'].shift(1)) / 3
        df['Support1'] = 2 * df['Pivot'] - df['High'].shift(1)
        df['Resistance1'] = 2 * df['Pivot'] - df['Low'].shift(1)
        return df
    
    df = pivot_points(df)

    # Derived features for model
    df['Price_to_EMA50'] = df['Close'] / df['EMA50'].replace(0, np.nan)
    df['Price_to_VWAP'] = df['Close'] / df['VWAP'].replace(0, np.nan)
    df['Volume_Change'] = df['Volume'].pct_change().replace([np.inf, -np.inf], np.nan).fillna(0)
    df['Price_Change'] = df['Close'].pct_change().replace([np.inf, -np.inf], np.nan).fillna(0)
    df['RSI_Change'] = df['RSI'].pct_change().replace([np.inf, -np.inf], np.nan).fillna(0)
    df['OBV_Change'] = df['OBV'].pct_change().replace([np.inf, -np.inf], np.nan).fillna(0)
    
    # Handle NaN values
    df = df.fillna(method='ffill').fillna(method='bfill')
    
    return df