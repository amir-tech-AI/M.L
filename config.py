import json
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_config(file_path="config.json"):
    """
    Load configuration from a JSON file.
    
    Args:
        file_path (str): Path to the configuration file.
    
    Returns:
        dict: Configuration dictionary.
    
    Raises:
        FileNotFoundError: If config file is not found.
        ValueError: If config values are invalid.
    """
    if not os.path.exists(file_path):
        logger.warning(f"Config file {file_path} not found, using default config")
        return validate_config(DEFAULT_CONFIG)
    
    with open(file_path, 'r') as f:
        config = json.load(f)
    
    return validate_config(config)

def validate_config(config):
    """
    Validate configuration values.
    
    Args:
        config (dict): Configuration dictionary.
    
    Returns:
        dict: Validated configuration.
    
    Raises:
        ValueError: If any configuration value is invalid.
    """
    defaults = config.get('defaults', {})
    if not 0 < defaults.get('risk_per_trade', 0) < 1:
        raise ValueError("risk_per_trade must be between 0 and 1")
    if defaults.get('leverage', 0) < 1:
        raise ValueError("leverage must be positive")
    if defaults.get('initial_capital', 0) <= 0:
        raise ValueError("initial_capital must be positive")
    
    for exchange, fees in config.get('exchanges', {}).items():
        if not (0 <= fees.get('maker_fee', 0) < 1 and 0 <= fees.get('taker_fee', 0) < 1):
            raise ValueError(f"Invalid fees for {exchange}")
    
    logger.info("Configuration validated successfully")
    return config

# Default configuration (fallback)
DEFAULT_CONFIG = {
    "exchanges": {
        "Binance": {"maker_fee": 0.001, "taker_fee": 0.001},
        "KuCoin": {"maker_fee": 0.001, "taker_fee": 0.001},
        "Bybit": {"maker_fee": 0.00075, "taker_fee": 0.00075},
        "MEXC": {"maker_fee": 0.002, "taker_fee": 0.002},
        "Huobi": {"maker_fee": 0.002, "taker_fee": 0.002},
        "Gate.io": {"maker_fee": 0.002, "taker_fee": 0.002}
    },
    "defaults": {
        "initial_capital": 100.0,
        "risk_per_trade": 0.01,
        "leverage": 3,
        "symbol": "BTC/USDT",
        "timeframe": "15m",
        "data_period": "60d",
        "max_candles": 10000
    },
    "indicators": {
        "EMA": {"short_period": 50, "long_period": 200},
        "MACD": {"fast_period": 12, "slow_period": 26, "signal_period": 9}
    },
    "model": {
        "xgboost": {"n_estimators": 200, "learning_rate": 0.1}
    },
    "valid_symbols": [
        "BTC/USDT", "ETH/USDT", "XRP/USDT", "LTC/USDT", "BCH/USDT", "FLOKI/USDT", "DOGE/USDT",
        "BTC-USD", "ETH-USD", "XRP-USD", "LTC-USD", "BCH-USD"
    ]
}