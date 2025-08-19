import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def cumulative_returns(trades):
    """
    Calculate cumulative returns from a list of trade objects or percentage returns.
    
    Args:
        trades: List of trade objects with profit_pct attribute or list of percentage returns.
    
    Returns:
        pd.Series: Cumulative returns as percentages.
    """
    try:
        # Check if trades is a list of objects with profit_pct or direct percentages
        if not trades:
            logger.warning("No trades provided for cumulative returns calculation")
            return pd.Series([0])
        
        if all(hasattr(t, 'profit_pct') for t in trades):
            returns = [t.profit_pct / 100 for t in trades]  # Convert percentage to decimal
        else:
            returns = [t / 100 for t in trades]  # Assume direct percentages
        
        cum_returns = pd.Series([1 + r for r in returns]).cumprod() - 1
        return cum_returns * 100  # Convert back to percentage
    except Exception as e:
        logger.error(f"Error calculating cumulative returns: {str(e)}")
        raise

def plot_equity_curve(equity_curve, timestamps=None):
    """
    Plot the equity curve with optional timestamps for x-axis.
    
    Args:
        equity_curve: List or array of equity values.
        timestamps: Optional list of timestamps for x-axis (default: trade indices).
    """
    try:
        equity_curve = np.array(equity_curve)
        if np.any(np.isnan(equity_curve)) or np.any(np.isinf(equity_curve)):
            logger.error("Equity curve contains NaN or infinite values")
            raise ValueError("Invalid equity curve data")
        
        plt.figure(figsize=(10, 6))
        if timestamps is not None:
            plt.plot(timestamps, equity_curve, label='Equity Curve')
            plt.xlabel('Date')
            plt.xticks(rotation=45)
        else:
            plt.plot(equity_curve, label='Equity Curve')
            plt.xlabel('Trade Number')
        
        plt.ylabel('Capital ($)')
        plt.title('Equity Curve')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()
    except Exception as e:
        logger.error(f"Error plotting equity curve: {str(e)}")
        raise