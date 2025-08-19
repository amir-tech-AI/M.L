# strategy.py - بهبود یافته با حل نقاط ضعف

import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class Trade:
    """Class representing a single trade."""
    def __init__(self, entry_price, direction, stop_loss, take_profit, entry_idx, position_size, fees):
        self.entry_price = entry_price
        self.direction = direction
        self.stop_loss = stop_loss
        self.take_profit = take_profit
        self.entry_idx = entry_idx
        self.position_size = position_size
        self.fees = fees
        self.closed = False
        self.exit_price = None
        self.exit_idx = None
        self.profit_pct = 0
        self.trailing_stop = stop_loss

    def check_exit(self, price, idx):
        """Check if trade should be closed based on TP, SL, or trailing stop."""
        if self.closed:
            return False

        if self.direction == 'long':
            if price >= self.take_profit or price <= self.trailing_stop:
                self.exit_price = self.take_profit if price >= self.take_profit else self.trailing_stop
                self.exit_idx = idx
                self.closed = True
                return True
            # Dynamic trailing stop
            risk_distance = self.entry_price - self.stop_loss
            new_trailing = price - risk_distance * 0.5  # 50% of original risk
            self.trailing_stop = max(self.trailing_stop, new_trailing)

        else:  # short
            if price <= self.take_profit or price >= self.trailing_stop:
                self.exit_price = self.take_profit if price <= self.take_profit else self.trailing_stop
                self.exit_idx = idx
                self.closed = True
                return True
            risk_distance = self.stop_loss - self.entry_price
            new_trailing = price + risk_distance * 0.5
            self.trailing_stop = min(self.trailing_stop, new_trailing)

        return False

    def calc_profit(self):
        """Calculate net profit percentage including fees."""
        if not self.closed:
            return 0
        
        gross_return = ((self.exit_price - self.entry_price) / self.entry_price) if self.direction == 'long' else ((self.entry_price - self.exit_price) / self.entry_price)
        total_fees = self.fees.get('maker_fee', 0.001) + self.fees.get('taker_fee', 0.001)
        net_profit = gross_return - total_fees
        self.profit_pct = net_profit * 100
        return self.profit_pct

def prepare_features(df):
    """Prepare robust feature set from available indicators."""
    try:
        # Comprehensive feature list - use only available columns
        potential_features = [
            'Price_to_EMA50', 'Price_to_VWAP', 'Volume_Change', 'Price_Change', 
            'RSI_Change', 'OBV_Change', 'MACD', 'MACD_SIGNAL', 'RSI', 'ATR',
            'Supertrend_Trend', 'EMA50', 'EMA200', 'VWAP', 'OBV'
        ]
        
        # Select only available features
        available_features = [f for f in potential_features if f in df.columns]
        
        if len(available_features) < 3:
            raise ValueError(f"Insufficient features available: {available_features}")
        
        # Create feature matrix
        X = df[available_features].copy()
        
        # Create target: future return direction (1 for up, 0 for down)
        y = np.where(df['Close'].shift(-1) > df['Close'], 1, 0)
        
        # Remove last row (no future price)
        X = X.iloc[:-1]
        y = y[:-1]
        
        # Clean data
        X = X.fillna(method='ffill').fillna(0)
        X = X.replace([np.inf, -np.inf], 0)
        
        # Remove invalid entries
        valid_mask = ~(np.isnan(y) | np.isinf(y))
        X = X[valid_mask]
        y = y[valid_mask]
        
        logger.info(f"Features prepared: {len(available_features)} features, {len(X)} samples")
        return X, y
        
    except Exception as e:
        logger.error(f"Error preparing features: {str(e)}")
        raise

def train_model(X, y):
    """Train XGBoost model with optimized parameters."""
    try:
        if len(X) < 50:
            raise ValueError("Insufficient data for model training")
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Optimized XGBoost parameters
        model = XGBClassifier(
            n_estimators=50,  # Reduced for faster training
            max_depth=4,      # Prevent overfitting
            learning_rate=0.15,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            eval_metric='logloss'
        )
        
        model.fit(X_scaled, y)
        logger.info(f"Model trained on {len(X)} samples with {X.shape[1]} features")
        return model, scaler
        
    except Exception as e:
        logger.error(f"Error training model: {str(e)}")
        raise

def compute_signal_strength(row):
    """Compute comprehensive signal strength (-1 to +1)."""
    try:
        signals = []
        
        # Trend signals
        if 'EMA50' in row and 'EMA200' in row and 'Close' in row:
            if pd.notna(row['EMA50']) and pd.notna(row['EMA200']):
                trend_signal = 1 if row['EMA50'] > row['EMA200'] else -1
                price_vs_ema = 0.5 if row['Close'] > row['EMA50'] else -0.5
                signals.extend([trend_signal, price_vs_ema])
        
        # Momentum signals
        if 'MACD' in row and 'MACD_SIGNAL' in row:
            if pd.notna(row['MACD']) and pd.notna(row['MACD_SIGNAL']):
                signals.append(1 if row['MACD'] > row['MACD_SIGNAL'] else -1)
        
        if 'RSI' in row and pd.notna(row['RSI']):
            if row['RSI'] > 70:
                signals.append(-0.8)  # Overbought
            elif row['RSI'] < 30:
                signals.append(0.8)   # Oversold
            else:
                signals.append((row['RSI'] - 50) / 50)  # Normalized momentum
        
        # Volume signals
        if 'Price_to_VWAP' in row and pd.notna(row['Price_to_VWAP']):
            signals.append(0.5 if row['Price_to_VWAP'] > 1 else -0.5)
        
        # Supertrend signal
        if 'Supertrend_Trend' in row and pd.notna(row['Supertrend_Trend']):
            signals.append(row['Supertrend_Trend'])
        
        # Calculate weighted average
        if signals:
            return np.clip(np.mean(signals), -1, 1)
        return 0
        
    except Exception as e:
        logger.warning(f"Error computing signal strength: {str(e)}")
        return 0

def dynamic_position_sizing(capital, risk_per_trade, atr, recent_performance):
    """Calculate position size based on recent performance and volatility."""
    try:
        base_risk = risk_per_trade
        
        # Adjust based on recent wins/losses
        if len(recent_performance) >= 3:
            recent_wins = sum(1 for p in recent_performance[-3:] if p > 0)
            if recent_wins == 0:  # 3 consecutive losses
                base_risk *= 0.5
            elif recent_wins == 3:  # 3 consecutive wins
                base_risk *= 1.2
        
        # Volatility adjustment
        if atr > 0:
            volatility_factor = min(1.5, max(0.7, 1 / (atr * 50)))  # Inverse volatility scaling
            base_risk *= volatility_factor
        
        return np.clip(base_risk, 0.005, 0.05)  # 0.5% to 5% max
        
    except Exception:
        return risk_per_trade

def run_strategy(df, fees, initial_capital, risk_per_trade, leverage):
    """
    Run optimized trading strategy.
    
    Returns: trades, equity_curve, long_trades, short_trades
    """
    try:
        trades = []
        open_positions = []
        capital = initial_capital
        equity_curve = [capital]
        long_trades = 0
        short_trades = 0
        recent_performance = []
        
        # Validate required columns
        required_cols = ['Close', 'High', 'Low', 'ATR']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        # Prepare features and train model
        X, y = prepare_features(df)
        model, scaler = train_model(X, y)
        
        # Get predictions
        X_scaled = scaler.transform(X)
        predictions = model.predict_proba(X_scaled)[:, 1]  # Probability of up move
        
        # Align predictions with DataFrame
        pred_series = pd.Series(predictions, index=X.index)
        df = df.join(pred_series.rename('ml_signal'), how='left')
        df['ml_signal'] = df['ml_signal'].fillna(0.5)
        
        # Compute signal strengths
        df['signal_strength'] = df.apply(compute_signal_strength, axis=1)
        
        # Main trading loop
        for i in range(100, len(df)):  # Start after sufficient history
            row = df.iloc[i]
            ml_signal = row.get('ml_signal', 0.5)
            signal_strength = row.get('signal_strength', 0)
            
            # Dynamic thresholds
            long_threshold = 0.6 + (0.1 if len(recent_performance) > 0 and recent_performance[-1] < 0 else 0)
            short_threshold = 0.4 - (0.1 if len(recent_performance) > 0 and recent_performance[-1] < 0 else 0)
            
            # Entry conditions
            atr = row['ATR'] if row['ATR'] > 0 else row['Close'] * 0.02
            
            # Long entry
            if (ml_signal > long_threshold and signal_strength > 0.3 and 
                len(open_positions) < 2):  # Max 2 concurrent positions
                
                sl = row['Close'] - (1.5 * atr)
                tp = row['Close'] + (2.5 * atr)  # 1:1.67 risk-reward
                
                dynamic_risk = dynamic_position_sizing(capital, risk_per_trade, atr, recent_performance)
                position_size = (dynamic_risk * capital) / (1.5 * atr)
                
                trade = Trade(row['Close'], 'long', sl, tp, i, position_size, fees)
                open_positions.append(trade)
                long_trades += 1
            
            # Short entry  
            elif (ml_signal < short_threshold and signal_strength < -0.3 and 
                  len(open_positions) < 2):
                
                sl = row['Close'] + (1.5 * atr)
                tp = row['Close'] - (2.5 * atr)
                
                dynamic_risk = dynamic_position_sizing(capital, risk_per_trade, atr, recent_performance)
                position_size = (dynamic_risk * capital) / (1.5 * atr)
                
                trade = Trade(row['Close'], 'short', sl, tp, i, position_size, fees)
                open_positions.append(trade)
                short_trades += 1
            
            # Check exits
            for trade in open_positions[:]:
                if trade.check_exit(row['Close'], i):
                    profit_pct = trade.calc_profit()
                    capital *= (1 + profit_pct / 100)
                    
                    trades.append(trade)
                    open_positions.remove(trade)
                    recent_performance.append(profit_pct)
                    
                    # Keep only last 10 trades for performance tracking
                    if len(recent_performance) > 10:
                        recent_performance.pop(0)
            
            equity_curve.append(capital)
        
        # Close remaining positions
        if open_positions:
            final_price = df['Close'].iloc[-1]
            for trade in open_positions:
                trade.exit_price = final_price
                trade.exit_idx = len(df) - 1
                trade.closed = True
                profit_pct = trade.calc_profit()
                capital *= (1 + profit_pct / 100)
                trades.append(trade)
        
        logger.info(f"Strategy completed: {len(trades)} total trades ({long_trades} long, {short_trades} short)")
        logger.info(f"Final capital: {capital:.2f} (Return: {((capital/initial_capital-1)*100):.2f}%)")
        
        return trades, equity_curve, long_trades, short_trades
        
    except Exception as e:
        logger.error(f"Strategy execution failed: {str(e)}")
        raise

def calculate_kelly_criterion(win_rate, avg_win, avg_loss):
    """Calculate Kelly criterion for optimal position sizing."""
    try:
        if avg_loss == 0 or win_rate <= 0 or win_rate >= 1:
            return 0.01
        
        kelly = win_rate - ((1 - win_rate) * avg_win / abs(avg_loss))
        return np.clip(kelly, 0.005, 0.05)  # Cap between 0.5% and 5%
        
    except Exception:
        return 0.01