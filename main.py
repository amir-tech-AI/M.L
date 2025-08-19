import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime
import sys
import os
import logging
from indicators import add_indicators
from strategy import run_strategy
from plotting import plot_price_signals
from backtest import plot_equity_curve
from backtest import cumulative_returns
from data_loader import load_data

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set encoding for CMD compatibility
sys.stdout.reconfigure(encoding='utf-8')

def main():
    """
    Main function to run the trading backtest system.
    """
    logger.info("Starting trading backtest system")
    
    # Exchange selection
    print("Select exchange:")
    print("1. Binance\n2. KuCoin\n3. Bybit\n4. MEXC\n5. Huobi\n6. Gate.io")
    exchange = input("Enter exchange number (default 1): ") or "1"
    exchange_index = int(exchange) - 1
    exchange_name = ['binance', 'kucoin', 'bybit', 'mexc', 'huobi', 'gateio'][exchange_index]
    exchange_fees = {
        '1': {'maker_fee': 0.001, 'taker_fee': 0.001},
        '2': {'maker_fee': 0.001, 'taker_fee': 0.001},
        '3': {'maker_fee': 0.00075, 'taker_fee': 0.00075},
        '4': {'maker_fee': 0.002, 'taker_fee': 0.002},
        '5': {'maker_fee': 0.002, 'taker_fee': 0.002},
        '6': {'maker_fee': 0.002, 'taker_fee': 0.002}
    }
    fees = exchange_fees.get(exchange, {'maker_fee': 0.002, 'taker_fee': 0.002})
    logger.info(f"Selected exchange: {exchange_name} | Maker fee: {fees['maker_fee']*100:.2f}%, Taker fee: {fees['taker_fee']*100:.2f}%")
    
    # User inputs
    symbol = input("Enter trading symbol (default BTC/USDT): ") or "BTC/USDT"
    timeframe = input("Enter timeframe (default 15m): ") or "15m"
    initial_capital = float(input("Enter initial capital in USDT (default 100): ") or 100)
    leverage = int(input("Enter leverage (default 1): ") or 1)
    risk_per_trade = float(input("Enter risk per trade as decimal (default 0.01): ") or 0.01)
    
    # Validate inputs
    if initial_capital <= 0:
        logger.error("Initial capital must be positive")
        raise ValueError("Initial capital must be positive")
    if leverage < 1:
        logger.error("Leverage must be positive")
        raise ValueError("Leverage must be positive")
    if not 0 < risk_per_trade < 1:
        logger.error("Risk per trade must be between 0 and 1")
        raise ValueError("Risk per trade must be between 0 and 1")
    
    # Load data (try ccxt first for crypto symbols, fallback to yfinance for non-crypto)
    data = None
    if symbol.upper().endswith('/USDT'):
        logger.info(f"Attempting to load data for {symbol} from ccxt with exchange {exchange_name}")
        try:
            data = load_data(symbol.strip(), timeframe.strip(), source='ccxt', exchange_name=exchange_name)
        except Exception as e:
            logger.error(f"Failed to load data from ccxt: {str(e)}")
            raise ValueError(f"Could not load data for {symbol} with timeframe {timeframe}")
    else:
        logger.info("Attempting to load data from yfinance")
        try:
            data = load_data(symbol.strip(), timeframe.strip(), source='yfinance')
        except Exception as e:
            logger.warning(f"yfinance failed: {str(e)}. Attempting ccxt with exchange {exchange_name}")
            try:
                data = load_data(symbol.strip(), timeframe.strip(), source='ccxt', exchange_name=exchange_name)
            except Exception as e:
                logger.error(f"Failed to load data from ccxt: {str(e)}")
                raise ValueError(f"Could not load data for {symbol} with timeframe {timeframe}")
    
    if data is None:
        raise ValueError(f"No data available for {symbol} with timeframe {timeframe}")
    
    # Debug data
    logger.info(f"Data columns: {data.columns.tolist()}")
    logger.info(f"Sample data: {data[['Open', 'High', 'Low', 'Close', 'Volume']].head()}")
    
    # Add indicators
    try:
        data = add_indicators(data)
    except ValueError as e:
        logger.error(f"Failed to add indicators: {str(e)}")
        raise
    
    # Run strategy
    try:
        trades, equity_curve, long_trades, short_trades = run_strategy(data, fees, initial_capital, risk_per_trade, leverage)
        logger.info(f"Sample trades: {[t.__dict__ for t in trades[:5]]}")
    except Exception as e:
        logger.error(f"Failed to run strategy: {str(e)}")
        raise
    
    # Calculate cumulative returns
    cum_returns = cumulative_returns(trades)
    
    # Performance metrics
    total_trades = len(trades)
    wins = len([t for t in trades if t.profit_pct > 0])
    win_rate = (wins / total_trades * 100) if total_trades > 0 else 0
    avg_win = np.mean([t.profit_pct for t in trades if t.profit_pct > 0]) if wins > 0 else 0
    avg_loss = np.mean([t.profit_pct for t in trades if t.profit_pct <= 0]) if total_trades - wins > 0 else 0
    equity_curve = np.array(equity_curve)
    drawdowns = 1 - equity_curve / np.maximum.accumulate(equity_curve)
    max_drawdown = drawdowns.max() * 100 if len(drawdowns) > 0 else 0
    final_capital = equity_curve[-1] if len(equity_curve) > 0 else initial_capital
    
    # Risk-adjusted metrics
    daily_returns = pd.Series(equity_curve).pct_change().dropna()
    sharpe_ratio = (daily_returns.mean() / daily_returns.std() * np.sqrt(252)) if not daily_returns.empty else 0
    downside_returns = daily_returns[daily_returns < 0]
    sortino_ratio = (daily_returns.mean() / downside_returns.std() * np.sqrt(252)) if not downside_returns.empty else 0
    gross_profit = sum(trade.profit_pct for trade in trades if trade.profit_pct > 0)
    gross_loss = abs(sum(trade.profit_pct for trade in trades if trade.profit_pct <= 0))
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else np.inf
    expectancy = (win_rate / 100 * avg_win) + ((100 - win_rate) / 100 * avg_loss)
    
    # Performance summary
    print("\n### Performance Summary")
    print("| Metric              | Value        |")
    print("|---------------------|--------------|")
    print(f"| Total Trades        | {total_trades:>12} |")
    print(f"| Long Trades         | {long_trades:>12} |")
    print(f"| Short Trades        | {short_trades:>12} |")
    print(f"| Win Rate (%)        | {win_rate:>12.2f} |")
    print(f"| Average Win (%)     | {avg_win:>12.2f} |")
    print(f"| Average Loss (%)    | {avg_loss:>12.2f} |")
    print(f"| Max Drawdown (%)    | {max_drawdown:>12.2f} |")
    print(f"| Final Capital ($)   | {final_capital:>12.2f} |")
    print(f"| Sharpe Ratio        | {sharpe_ratio:>12.2f} |")
    print(f"| Sortino Ratio       | {sortino_ratio:>12.2f} |")
    print(f"| Profit Factor       | {profit_factor:>12.2f} |")
    print(f"| Expectancy (%)      | {expectancy:>12.2f} |")
    
    # Save report
    report = pd.DataFrame({
        'Timestamp': [datetime.now().strftime('%Y-%m-%d %H:%M:%S')],
        'Exchange': [exchange_name],
        'Symbol': [symbol],
        'Timeframe': [timeframe],
        'Leverage': [leverage],
        'Risk per Trade (%)': [risk_per_trade * 100],
        'Total Trades': [total_trades],
        'Long Trades': [long_trades],
        'Short Trades': [short_trades],
        'Win Rate (%)': [round(win_rate, 2)],
        'Average Win (%)': [round(avg_win, 2)],
        'Average Loss (%)': [round(avg_loss, 2)],
        'Max Drawdown (%)': [round(max_drawdown, 2)],
        'Final Capital ($)': [round(final_capital, 2)],
        'Sharpe Ratio': [round(sharpe_ratio, 2)],
        'Sortino Ratio': [round(sortino_ratio, 2)],
        'Profit Factor': [round(profit_factor, 2)],
        'Expectancy (%)': [round(expectancy, 2)]
    })
    
    csv_file = 'trading_report.csv'
    write_header = True
    if os.path.exists(csv_file):
        existing_cols = pd.read_csv(csv_file, nrows=0).columns.tolist()
        if existing_cols == report.columns.tolist():
            write_header = False
    
    report.to_csv(csv_file, mode='a', header=write_header, index=False, sep=',')
    logger.info("Trading report updated in trading_report.csv")
    
    # Plot results
    timestamps = data.index if len(equity_curve) == len(data) else None
    plot_price_signals(data, trades)
    plot_equity_curve(equity_curve, timestamps)

if __name__ == "__main__":
    main()