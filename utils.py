# utils.py - Optimized utility functions for trading system
import os
import json
import hashlib
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Union, Any
from datetime import datetime

# Setup basic logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SafeDict:
    """Safe dictionary access with dot notation and defaults"""
    
    def __init__(self, data: Dict = None):
        self._data = data or {}
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get value with dot notation (e.g., 'trading.risk_per_trade')"""
        try:
            keys = key.split('.')
            value = self._data
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def set(self, key: str, value: Any):
        """Set value with dot notation"""
        keys = key.split('.')
        data = self._data
        for k in keys[:-1]:
            if k not in data:
                data[k] = {}
            data = data[k]
        data[keys[-1]] = value

def load_json_config(file_path: str, default: Dict = None) -> Dict:
    """Load JSON config with fallback to default"""
    try:
        if os.path.exists(file_path):
            with open(file_path, 'r', encoding='utf-8') as f:
                return json.load(f)
    except Exception as e:
        logger.warning(f"Failed to load {file_path}: {e}")
    return default or {}

def safe_write_file(file_path: str, content: str, create_dirs: bool = True) -> bool:
    """Write file with directory creation and error handling"""
    try:
        if create_dirs:
            Path(file_path).parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)
        return True
    except Exception as e:
        logger.error(f"Failed to write {file_path}: {e}")
        return False

def validate_numeric(value: Any, min_val: float = None, max_val: float = None, default: float = None) -> float:
    """Validate and sanitize numeric values"""
    try:
        num = float(value)
        if np.isnan(num) or np.isinf(num):
            raise ValueError("Invalid numeric value")
        if min_val is not None and num < min_val:
            return default if default is not None else min_val
        if max_val is not None and num > max_val:
            return default if default is not None else max_val
        return num
    except (ValueError, TypeError):
        return default if default is not None else 0.0

def clean_dataframe(df: pd.DataFrame, required_cols: List[str] = None) -> pd.DataFrame:
    """Clean DataFrame: handle NaN, inf values and validate columns"""
    if df is None or df.empty:
        raise ValueError("DataFrame is empty")
    
    # Check required columns
    if required_cols:
        missing = [col for col in required_cols if col not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
    
    # Clean numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        df[col] = df[col].replace([np.inf, -np.inf], np.nan)
        df[col] = df[col].fillna(method='ffill').fillna(0)
    
    return df

def timestamp_now() -> str:
    """Get current timestamp in standard format"""
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')

def format_percentage(value: float, decimals: int = 2) -> str:
    """Format number as percentage"""
    try:
        return f"{float(value):.{decimals}f}%"
    except (ValueError, TypeError):
        return "0.00%"

def format_currency(value: float, symbol: str = "$", decimals: int = 2) -> str:
    """Format number as currency"""
    try:
        return f"{symbol}{float(value):,.{decimals}f}"
    except (ValueError, TypeError):
        return f"{symbol}0.00"

def calculate_returns(prices: List[float]) -> List[float]:
    """Calculate percentage returns from price series"""
    if len(prices) < 2:
        return []
    
    returns = []
    for i in range(1, len(prices)):
        if prices[i-1] != 0:
            ret = (prices[i] - prices[i-1]) / prices[i-1] * 100
            returns.append(validate_numeric(ret, default=0.0))
        else:
            returns.append(0.0)
    
    return returns

def hash_string(text: str) -> str:
    """Generate MD5 hash of string"""
    return hashlib.md5(str(text).encode('utf-8')).hexdigest()

def ensure_list(value: Any) -> List:
    """Ensure value is a list"""
    if isinstance(value, list):
        return value
    elif value is None:
        return []
    else:
        return [value]

def merge_configs(*configs: Dict) -> Dict:
    """Merge multiple configuration dictionaries"""
    result = {}
    for config in configs:
        if isinstance(config, dict):
            result.update(config)
    return result

def get_file_size(file_path: str) -> str:
    """Get human readable file size"""
    try:
        size = os.path.getsize(file_path)
        for unit in ['B', 'KB', 'MB', 'GB']:
            if size < 1024:
                return f"{size:.1f}{unit}"
            size /= 1024
        return f"{size:.1f}TB"
    except OSError:
        return "Unknown"

class PerformanceTimer:
    """Simple performance timing context manager"""
    
    def __init__(self, description: str = "Operation"):
        self.description = description
        self.start_time = None
    
    def __enter__(self):
        self.start_time = datetime.now()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        duration = (datetime.now() - self.start_time).total_seconds()
        logger.debug(f"{self.description} completed in {duration:.3f}s")

def retry_on_exception(func, max_retries: int = 3, exceptions: tuple = (Exception,)):
    """Simple retry decorator for functions"""
    def wrapper(*args, **kwargs):
        last_exception = None
        for attempt in range(max_retries):
            try:
                return func(*args, **kwargs)
            except exceptions as e:
                last_exception = e
                if attempt < max_retries - 1:
                    logger.warning(f"Attempt {attempt + 1} failed: {e}")
                    continue
        logger.error(f"All {max_retries} attempts failed: {last_exception}")
        raise last_exception
    return wrapper

# Compatibility functions for existing code
def safe_get(data: Dict, key: str, default: Any = None) -> Any:
    """Legacy function - use SafeDict instead"""
    return SafeDict(data).get(key, default)

def format_size(size_bytes: int) -> str:
    """Legacy function - use get_file_size instead"""
    return get_file_size(str(size_bytes)) if isinstance(size_bytes, int) else "0B"