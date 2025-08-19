import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import logging
from datetime import datetime
import warnings

plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'
plt.rcParams['font.size'] = 10
warnings.filterwarnings('ignore', category=UserWarning)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def plot_price_signals(df, trades, save_path=None, show_indicators=True, figsize=(16, 10)):
    try:
        if df is None or df.empty:
            raise ValueError("DataFrame is empty or None")
        if 'Close' not in df.columns:
            raise ValueError("DataFrame must contain 'Close' column")
        if trades is None:
            trades = []
            logger.warning("No trades provided, plotting price only")
        
        if show_indicators and 'RSI' in df.columns:
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, 
                                          gridspec_kw={'height_ratios': [3, 1]},
                                          sharex=True)
        else:
            fig, ax1 = plt.subplots(1, 1, figsize=figsize)
            ax2 = None
        
        # Main price plot
        ax1.plot(df.index, df['Close'], label='Close Price', color='#2E86AB', linewidth=1.5)
        
        # Trend Indicators
        if 'EMA50' in df.columns and show_indicators:
            ax1.plot(df.index, df['EMA50'], label='EMA 50', color='orange', alpha=0.7, linewidth=1)
        if 'EMA200' in df.columns and show_indicators:
            ax1.plot(df.index, df['EMA200'], label='EMA 200', color='red', alpha=0.7, linewidth=1)
        if 'Supertrend' in df.columns and show_indicators:
            ax1.plot(df.index, df['Supertrend'], label='Supertrend', color='purple', alpha=0.7, linewidth=1)
        
        # Volume Indicator
        if 'VWAP' in df.columns and show_indicators:
            ax1.plot(df.index, df['VWAP'], label='VWAP', color='green', alpha=0.7, linewidth=1)
        
        # Support/Resistance
        if 'Support1' in df.columns and show_indicators:
            ax1.axhline(y=df['Support1'].iloc[-1], color='green', linestyle='--', alpha=0.5, label='Support1')
        if 'Resistance1' in df.columns and show_indicators:
            ax1.axhline(y=df['Resistance1'].iloc[-1], color='red', linestyle='--', alpha=0.5, label='Resistance1')

        # Plot trade signals
        if trades:
            entry_times, entry_prices, entry_colors, entry_markers = [], [], [], []
            exit_times, exit_prices, exit_colors, exit_markers = [], [], [], []
            
            for trade in trades:
                try:
                    if 0 <= trade.entry_idx < len(df):
                        entry_times.append(df.index[trade.entry_idx])
                        entry_prices.append(trade.entry_price)
                        entry_colors.append('green' if trade.direction == 'long' else 'red')
                        entry_markers.append('^' if trade.direction == 'long' else 'v')
                    
                    if trade.closed and hasattr(trade, 'exit_idx') and 0 <= trade.exit_idx < len(df):
                        exit_times.append(df.index[trade.exit_idx])
                        exit_prices.append(trade.exit_price)
                        profit = getattr(trade, 'profit_pct', 0)
                        exit_colors.append('lightgreen' if profit > 0 else 'lightcoral')
                        exit_markers.append('o' if profit > 0 else 'x')
                except (IndexError, AttributeError) as e:
                    logger.warning(f"Invalid trade data: {e}")
                    continue
            
            if entry_times:
                for color, marker in [('green', '^'), ('red', 'v')]:
                    mask = [c == color for c in entry_colors]
                    ax1.scatter([entry_times[i] for i in range(len(entry_times)) if mask[i]], 
                               [entry_prices[i] for i in range(len(entry_prices)) if mask[i]], 
                               c=color, marker=marker, s=100, label=f"{'Buy' if color == 'green' else 'Sell'} Signal")
            
            if exit_times:
                for color, marker in [('lightgreen', 'o'), ('lightcoral', 'x')]:
                    mask = [c == color for c in exit_colors]
                    ax1.scatter([exit_times[i] for i in range(len(exit_times)) if mask[i]], 
                               [exit_prices[i] for i in range(len(exit_prices)) if mask[i]], 
                               c=color, marker=marker, s=100, label=f"{'Profit' if color == 'lightgreen' else 'Loss'} Exit")

        ax1.set_title('Price Chart with Trade Signals')
        ax1.set_ylabel('Price ($)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # RSI Plot
        if ax2 and 'RSI' in df.columns:
            ax2.plot(df.index, df['RSI'], color='purple', linewidth=1)
            ax2.axhline(70, color='red', linestyle='--', alpha=0.7)
            ax2.axhline(30, color='green', linestyle='--', alpha=0.7)
            ax2.fill_between(df.index, 30, 70, alpha=0.1, color='yellow')
            ax2.set_title('RSI')
            ax2.set_ylim(0, 100)
            ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
            logger.info(f"Plot saved to {save_path}")
        plt.show()
        
    except Exception as e:
        logger.error(f"Error creating price signals plot: {str(e)}")
        plt.close('all')
        raise