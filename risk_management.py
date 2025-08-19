# risk_management.py
import numpy as np
import pandas as pd
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RiskManager:
    def __init__(self, initial_capital, max_risk_per_trade=0.02, max_drawdown_limit=20.0):
        """
        Initialize Risk Manager with enhanced features.
        
        Args:
            initial_capital (float): Starting capital
            max_risk_per_trade (float): Maximum risk per trade as decimal
            max_drawdown_limit (float): Maximum allowed drawdown percentage
        """
        self.initial_capital = float(initial_capital)
        self.capital = self.initial_capital
        self.max_capital = self.initial_capital
        self.max_risk_per_trade = max_risk_per_trade
        self.max_drawdown_limit = max_drawdown_limit
        
        # Trade tracking
        self.trades = []
        self.drawdowns = []
        self.daily_returns = []
        
        # Risk metrics
        self.consecutive_losses = 0
        self.max_consecutive_losses = 0
        self.risk_adjustment_factor = 1.0
        
        # Validation
        self._validate_inputs()

    def _validate_inputs(self):
        """Validate initialization parameters."""
        if self.initial_capital <= 0:
            raise ValueError("Initial capital must be positive")
        if not 0 < self.max_risk_per_trade < 1:
            raise ValueError("Max risk per trade must be between 0 and 1")
        if not 0 < self.max_drawdown_limit <= 100:
            raise ValueError("Max drawdown limit must be between 0 and 100")

    def calculate_position_size(self, entry_price, stop_loss, risk_per_trade=None, atr=None):
        """
        Calculate optimal position size based on risk parameters.
        
        Args:
            entry_price (float): Entry price
            stop_loss (float): Stop loss price
            risk_per_trade (float): Risk per trade (optional, uses adjusted risk)
            atr (float): Average True Range for volatility adjustment
            
        Returns:
            float: Position size in base currency
        """
        try:
            if risk_per_trade is None:
                risk_per_trade = self._get_adjusted_risk()
            
            # Calculate risk per unit
            risk_per_unit = abs(entry_price - stop_loss)
            
            if risk_per_unit <= 0:
                logger.warning("Invalid stop loss, using 1% of entry price as risk")
                risk_per_unit = entry_price * 0.01
            
            # ATR-based volatility adjustment
            if atr and atr > 0:
                volatility_multiplier = min(2.0, max(0.5, atr / (entry_price * 0.01)))
                risk_per_unit *= volatility_multiplier
            
            # Calculate position size
            risk_amount = self.capital * risk_per_trade
            position_size = risk_amount / risk_per_unit
            
            # Maximum position size limit (never risk more than 50% of capital on a single trade)
            max_position_value = self.capital * 0.5
            max_position_size = max_position_value / entry_price
            
            position_size = min(position_size, max_position_size)
            
            logger.debug(f"Position size calculated: {position_size:.4f}, Risk: {risk_per_trade:.3f}")
            return position_size
            
        except Exception as e:
            logger.error(f"Error calculating position size: {str(e)}")
            return 0

    def _get_adjusted_risk(self):
        """
        Get dynamically adjusted risk based on recent performance.
        
        Returns:
            float: Adjusted risk per trade
        """
        base_risk = self.max_risk_per_trade
        
        # Reduce risk after consecutive losses
        if self.consecutive_losses >= 3:
            reduction_factor = 0.5 ** (self.consecutive_losses - 2)
            self.risk_adjustment_factor = max(0.25, reduction_factor)
        elif self.consecutive_losses == 0 and len(self.trades) > 10:
            # Increase risk slightly after winning streak (but cap it)
            recent_wins = sum(1 for t in self.trades[-5:] if t > 0)
            if recent_wins >= 4:
                self.risk_adjustment_factor = min(1.5, self.risk_adjustment_factor * 1.1)
        else:
            # Gradual return to normal risk
            self.risk_adjustment_factor = min(1.0, self.risk_adjustment_factor * 1.05)
        
        # Current drawdown adjustment
        current_drawdown = self.get_current_drawdown()
        if current_drawdown > self.max_drawdown_limit * 0.7:
            drawdown_factor = max(0.3, 1 - (current_drawdown / self.max_drawdown_limit))
            self.risk_adjustment_factor *= drawdown_factor
        
        adjusted_risk = base_risk * self.risk_adjustment_factor
        return max(0.001, min(self.max_risk_per_trade, adjusted_risk))

    def record_trade(self, profit_pct, entry_price=None, exit_price=None):
        """
        Record a completed trade and update risk metrics.
        
        Args:
            profit_pct (float): Profit percentage
            entry_price (float): Entry price (optional)
            exit_price (float): Exit price (optional)
        """
        try:
            # Validation
            if not isinstance(profit_pct, (int, float)) or np.isnan(profit_pct) or np.isinf(profit_pct):
                logger.warning(f"Invalid profit_pct: {profit_pct}, setting to 0")
                profit_pct = 0
            
            # Update capital
            self.trades.append(profit_pct)
            self.capital *= (1 + profit_pct / 100)
            
            # Track peak capital
            if self.capital > self.max_capital:
                self.max_capital = self.capital
            
            # Calculate current drawdown
            current_drawdown = (self.max_capital - self.capital) / self.max_capital * 100
            self.drawdowns.append(current_drawdown)
            
            # Update consecutive losses
            if profit_pct <= 0:
                self.consecutive_losses += 1
                self.max_consecutive_losses = max(self.max_consecutive_losses, self.consecutive_losses)
            else:
                self.consecutive_losses = 0
            
            # Record daily return for Sharpe/Sortino calculation
            self.daily_returns.append(profit_pct)
            
            logger.debug(f"Trade recorded: {profit_pct:.2f}%, Capital: {self.capital:.2f}, "
                        f"DD: {current_drawdown:.2f}%, Consecutive losses: {self.consecutive_losses}")
            
        except Exception as e:
            logger.error(f"Error recording trade: {str(e)}")
            raise

    def get_current_drawdown(self):
        """Get current drawdown percentage."""
        if self.max_capital <= 0:
            return 0
        return (self.max_capital - self.capital) / self.max_capital * 100

    def should_stop_trading(self):
        """
        Check if trading should be stopped based on risk limits.
        
        Returns:
            tuple: (should_stop, reason)
        """
        current_dd = self.get_current_drawdown()
        
        # Maximum drawdown limit
        if current_dd >= self.max_drawdown_limit:
            return True, f"Maximum drawdown limit reached: {current_dd:.2f}%"
        
        # Consecutive losses limit
        if self.consecutive_losses >= 10:
            return True, f"Too many consecutive losses: {self.consecutive_losses}"
        
        # Capital below minimum threshold
        if self.capital < self.initial_capital * 0.3:
            return True, f"Capital below 30% of initial: {self.capital:.2f}"
        
        return False, None

    def calculate_kelly_criterion(self):
        """
        Calculate Kelly criterion for optimal position sizing.
        
        Returns:
            float: Kelly percentage (capped at max_risk_per_trade)
        """
        if len(self.trades) < 10:
            return self.max_risk_per_trade * 0.5  # Conservative start
        
        wins = [t for t in self.trades if t > 0]
        losses = [t for t in self.trades if t <= 0]
        
        if not wins or not losses:
            return self.max_risk_per_trade * 0.5
        
        win_rate = len(wins) / len(self.trades)
        avg_win = np.mean(wins) / 100  # Convert to decimal
        avg_loss = abs(np.mean(losses)) / 100  # Convert to decimal
        
        if avg_loss == 0:
            return self.max_risk_per_trade
        
        kelly = win_rate - ((1 - win_rate) * avg_win / avg_loss)
        kelly = max(0.001, min(self.max_risk_per_trade, kelly))
        
        logger.debug(f"Kelly criterion: {kelly:.4f}")
        return kelly

    def get_var(self, confidence_level=0.05):
        """
        Calculate Value at Risk (VaR).
        
        Args:
            confidence_level (float): Confidence level (default 5%)
            
        Returns:
            float: VaR percentage
        """
        if len(self.trades) < 10:
            return 0
        
        returns = np.array(self.trades)
        return np.percentile(returns, confidence_level * 100)

    def summary(self):
        """
        Generate comprehensive risk and performance summary.
        
        Returns:
            dict: Complete performance metrics matching main.py format
        """
        try:
            trades = self.trades
            wins = [t for t in trades if t > 0]
            losses = [t for t in trades if t <= 0]
            total = len(trades)

            if total == 0:
                return self._empty_summary()

            # Basic metrics
            win_rate = len(wins) / total * 100
            avg_win = np.mean(wins) if wins else 0
            avg_loss = np.mean(losses) if losses else 0
            max_dd = max(self.drawdowns) if self.drawdowns else 0

            # Profit Factor
            gross_profit = sum(wins)
            gross_loss = abs(sum(losses))
            profit_factor = gross_profit / gross_loss if gross_loss > 0 else np.inf

            # Risk-adjusted returns
            if total > 1 and len(self.daily_returns) > 1:
                returns_array = np.array(self.daily_returns)
                mean_ret = np.mean(returns_array)
                std_ret = np.std(returns_array, ddof=1)
                
                # Sharpe Ratio (annualized)
                sharpe_ratio = (mean_ret / std_ret) * np.sqrt(252) if std_ret > 0 else 0
                
                # Sortino Ratio (annualized, using downside deviation)
                downside_returns = returns_array[returns_array < 0]
                downside_std = np.std(downside_returns, ddof=1) if len(downside_returns) > 1 else std_ret
                sortino_ratio = (mean_ret / downside_std) * np.sqrt(252) if downside_std > 0 else 0
            else:
                sharpe_ratio = 0
                sortino_ratio = 0

            # Expectancy (ریاضی امید هر معامله)
            expectancy = (win_rate/100 * avg_win) + ((100 - win_rate)/100 * avg_loss)

            # Additional risk metrics
            var_5 = self.get_var(0.05)
            kelly_optimal = self.calculate_kelly_criterion()
            
            # Recovery factor
            total_return = (self.capital - self.initial_capital) / self.initial_capital * 100
            recovery_factor = total_return / max_dd if max_dd > 0 else np.inf

            summary_dict = {
                'total_trades': total,
                'win_rate': win_rate,
                'avg_win': avg_win,
                'avg_loss': avg_loss,
                'max_drawdown': max_dd,
                'final_capital': self.capital,
                'profit_factor': profit_factor,
                'sharpe_ratio': sharpe_ratio,
                'sortino_ratio': sortino_ratio,  # این کلید مهم برای main.py
                'expectancy': expectancy,
                'current_drawdown': self.get_current_drawdown(),
                'consecutive_losses': self.consecutive_losses,
                'max_consecutive_losses': self.max_consecutive_losses,
                'var_5': var_5,
                'kelly_optimal': kelly_optimal * 100,  # Convert to percentage
                'recovery_factor': recovery_factor,
                'risk_adjustment_factor': self.risk_adjustment_factor,
                'total_return': total_return
            }
            
            # Ensure all values are finite
            for key, value in summary_dict.items():
                if isinstance(value, (int, float)) and (np.isnan(value) or np.isinf(value)):
                    logger.warning(f"Invalid value for {key}: {value}, setting to 0")
                    summary_dict[key] = 0
            
            return summary_dict
            
        except Exception as e:
            logger.error(f"Error generating summary: {str(e)}")
            return self._empty_summary()

    def _empty_summary(self):
        """Return empty summary with default values."""
        return {
            'total_trades': 0,
            'win_rate': 0.0,
            'avg_win': 0.0,
            'avg_loss': 0.0,
            'max_drawdown': 0.0,
            'final_capital': self.initial_capital,
            'profit_factor': 0.0,
            'sharpe_ratio': 0.0,
            'sortino_ratio': 0.0,
            'expectancy': 0.0,
            'current_drawdown': 0.0,
            'consecutive_losses': 0,
            'max_consecutive_losses': 0,
            'var_5': 0.0,
            'kelly_optimal': 0.0,
            'recovery_factor': 0.0,
            'risk_adjustment_factor': 1.0,
            'total_return': 0.0
        }

    def get_dynamic_risk(self, base_risk, market_volatility=None):
        """
        Calculate dynamic risk based on current portfolio state and market conditions.
        
        Args:
            base_risk (float): Base risk per trade
            market_volatility (float): Current market volatility (optional)
            
        Returns:
            float: Adjusted risk per trade
        """
        try:
            # Start with base risk
            adjusted_risk = base_risk
            
            # Apply risk adjustment factor
            adjusted_risk *= self.risk_adjustment_factor
            
            # Market volatility adjustment
            if market_volatility is not None and market_volatility > 0:
                # Higher volatility = lower risk
                volatility_adjustment = min(1.5, max(0.5, 1 / (market_volatility * 10)))
                adjusted_risk *= volatility_adjustment
            
            # Drawdown-based adjustment
            current_dd = self.get_current_drawdown()
            if current_dd > 10:
                dd_factor = max(0.3, 1 - (current_dd / 50))  # More aggressive reduction
                adjusted_risk *= dd_factor
            
            # Capital-based adjustment
            capital_ratio = self.capital / self.initial_capital
            if capital_ratio < 0.8:  # Lost 20% or more
                capital_factor = max(0.5, capital_ratio)
                adjusted_risk *= capital_factor
            
            # Ensure within bounds
            adjusted_risk = max(0.001, min(self.max_risk_per_trade, adjusted_risk))
            
            logger.debug(f"Dynamic risk: base={base_risk:.3f}, adjusted={adjusted_risk:.3f}, "
                        f"factor={self.risk_adjustment_factor:.3f}")
            
            return adjusted_risk
            
        except Exception as e:
            logger.error(f"Error calculating dynamic risk: {str(e)}")
            return base_risk * 0.5  # Conservative fallback

    def calculate_optimal_stop_loss(self, entry_price, direction, atr, risk_reward_ratio=2.0):
        """
        Calculate optimal stop loss based on ATR and risk management principles.
        
        Args:
            entry_price (float): Entry price
            direction (str): 'long' or 'short'
            atr (float): Average True Range
            risk_reward_ratio (float): Desired risk-reward ratio
            
        Returns:
            tuple: (stop_loss, take_profit)
        """
        try:
            if atr <= 0 or np.isnan(atr):
                atr = entry_price * 0.01  # 1% fallback
            
            # ATR-based stop loss
            atr_multiplier = max(1.5, min(3.0, 2.0))  # Dynamic between 1.5x and 3x ATR
            
            if direction == 'long':
                stop_loss = entry_price - (atr * atr_multiplier)
                take_profit = entry_price + (atr * atr_multiplier * risk_reward_ratio)
            else:  # short
                stop_loss = entry_price + (atr * atr_multiplier)
                take_profit = entry_price - (atr * atr_multiplier * risk_reward_ratio)
            
            # Ensure minimum risk-reward ratio
            risk_amount = abs(entry_price - stop_loss)
            reward_amount = abs(take_profit - entry_price)
            
            if reward_amount / risk_amount < risk_reward_ratio:
                if direction == 'long':
                    take_profit = entry_price + (risk_amount * risk_reward_ratio)
                else:
                    take_profit = entry_price - (risk_amount * risk_reward_ratio)
            
            return stop_loss, take_profit
            
        except Exception as e:
            logger.error(f"Error calculating stop loss: {str(e)}")
            # Fallback to simple percentage-based
            if direction == 'long':
                return entry_price * 0.98, entry_price * 1.04
            else:
                return entry_price * 1.02, entry_price * 0.96

    def get_risk_metrics(self):
        """
        Get comprehensive risk metrics.
        
        Returns:
            dict: Risk metrics including VaR, Sharpe, etc.
        """
        try:
            if len(self.trades) < 2:
                return {
                    'var_95': 0, 'var_99': 0, 'cvar_95': 0,
                    'sharpe_ratio': 0, 'sortino_ratio': 0,
                    'max_drawdown': 0, 'current_drawdown': 0,
                    'calmar_ratio': 0, 'sterling_ratio': 0,
                    'risk_adjusted_return': 0
                }
            
            returns = np.array(self.trades)
            
            # VaR calculations
            var_95 = np.percentile(returns, 5)
            var_99 = np.percentile(returns, 1)
            
            # Conditional VaR (Expected Shortfall)
            cvar_95 = np.mean(returns[returns <= var_95]) if np.any(returns <= var_95) else var_95
            
            # Risk-adjusted ratios
            mean_return = np.mean(returns)
            std_return = np.std(returns, ddof=1)
            
            sharpe_ratio = (mean_return / std_return) * np.sqrt(252) if std_return > 0 else 0
            
            # Sortino ratio (downside deviation)
            downside_returns = returns[returns < 0]
            downside_std = np.std(downside_returns, ddof=1) if len(downside_returns) > 1 else std_return
            sortino_ratio = (mean_return / downside_std) * np.sqrt(252) if downside_std > 0 else 0
            
            # Calmar ratio (annual return / max drawdown)
            max_dd = max(self.drawdowns) if self.drawdowns else 0.01
            annual_return = mean_return * 252
            calmar_ratio = annual_return / max_dd if max_dd > 0 else 0
            
            # Sterling ratio
            sterling_ratio = annual_return / (max_dd + 10) if max_dd >= 0 else 0
            
            # Risk-adjusted return
            total_return = (self.capital - self.initial_capital) / self.initial_capital * 100
            risk_adjusted_return = total_return / max(max_dd, 1)
            
            return {
                'var_95': var_95,
                'var_99': var_99,
                'cvar_95': cvar_95,
                'sharpe_ratio': sharpe_ratio,
                'sortino_ratio': sortino_ratio,
                'max_drawdown': max_dd,
                'current_drawdown': self.get_current_drawdown(),
                'calmar_ratio': calmar_ratio,
                'sterling_ratio': sterling_ratio,
                'risk_adjusted_return': risk_adjusted_return
            }
            
        except Exception as e:
            logger.error(f"Error calculating risk metrics: {str(e)}")
            return {}

    def reset(self):
        """Reset the risk manager to initial state."""
        self.capital = self.initial_capital
        self.max_capital = self.initial_capital
        self.trades = []
        self.drawdowns = []
        self.daily_returns = []
        self.consecutive_losses = 0
        self.max_consecutive_losses = 0
        self.risk_adjustment_factor = 1.0
        logger.info("Risk manager reset to initial state")

def input_risk_params():
    """
    Input risk parameters with enhanced validation.
    
    Returns:
        float: Risk per trade as decimal
    """
    while True:
        try:
            risk = input("Enter risk per trade as decimal (default 0.01 = 1%): ").strip()
            if risk == "":
                risk_pct = 0.01
            else:
                risk_pct = float(risk)
            
            if 0 < risk_pct < 1:
                break
            print("Please enter a decimal between 0 and 1 (e.g., 0.01 for 1%, 0.02 for 2%).")
        except ValueError:
            print("Invalid input. Enter a decimal number (e.g., 0.01).")
        except Exception as e:
            logger.error(f"Unexpected error in risk input: {str(e)}")
            print("An error occurred. Please try again.")
    
    return risk_pct

def calculate_portfolio_var(positions, correlation_matrix=None, confidence=0.05):
    """
    Calculate portfolio-level Value at Risk for multiple positions.
    
    Args:
        positions (list): List of position dictionaries with 'symbol', 'value', 'volatility'
        correlation_matrix (pd.DataFrame): Correlation matrix between assets
        confidence (float): Confidence level for VaR calculation
        
    Returns:
        float: Portfolio VaR
    """
    try:
        if not positions:
            return 0
        
        if len(positions) == 1:
            # Single asset VaR
            pos = positions[0]
            return pos['value'] * pos.get('volatility', 0.02) * np.sqrt(1) * 1.645  # 95% confidence
        
        # Multi-asset portfolio VaR (simplified)
        total_value = sum(pos['value'] for pos in positions)
        weighted_volatility = sum((pos['value'] / total_value) * pos.get('volatility', 0.02) 
                                for pos in positions)
        
        # Diversification benefit (assumes moderate correlation)
        diversification_factor = np.sqrt(len(positions)) * 0.8
        portfolio_volatility = weighted_volatility / diversification_factor
        
        # VaR calculation
        z_score = 1.645 if confidence == 0.05 else 2.326  # 95% or 99% confidence
        portfolio_var = total_value * portfolio_volatility * z_score
        
        return portfolio_var
        
    except Exception as e:
        logger.error(f"Error calculating portfolio VaR: {str(e)}")
        return 0

def stress_test_portfolio(risk_manager, stress_scenarios):
    """
    Perform stress testing on the portfolio.
    
    Args:
        risk_manager (RiskManager): Risk manager instance
        stress_scenarios (list): List of stress scenario dictionaries
        
    Returns:
        dict: Stress test results
    """
    try:
        if not stress_scenarios or not risk_manager.trades:
            logger.warning("No stress scenarios or trades for testing")
            return {}
        
        results = {}
        current_capital = risk_manager.capital
        
        for scenario in stress_scenarios:
            scenario_name = scenario.get('name', 'Unknown')
            market_drop = scenario.get('market_drop', 0.1)  # Default 10% drop
            
            # Simulate scenario impact
            stressed_capital = current_capital * (1 - market_drop)
            stress_drawdown = (current_capital - stressed_capital) / current_capital * 100
            
            # Recovery time estimation
            avg_monthly_return = np.mean(risk_manager.trades) * 21 if risk_manager.trades else 0
            recovery_months = (market_drop * 100 / avg_monthly_return) if avg_monthly_return > 0 else np.inf
            
            results[scenario_name] = {
                'stressed_capital': stressed_capital,
                'stress_drawdown': stress_drawdown,
                'recovery_months': min(recovery_months, 999)  # Cap at reasonable number
            }
        
        logger.info(f"Stress test completed for {len(stress_scenarios)} scenarios")
        return results
        
    except Exception as e:
        logger.error(f"Error in stress testing: {str(e)}")
        return {}

# Compatibility functions for main.py
def calculate_kelly_criterion(win_rate, avg_win, avg_loss):
    """
    Calculate Kelly criterion for optimal position sizing.
    Legacy function for backward compatibility.
    
    Args:
        win_rate (float): Win rate as percentage (0-100)
        avg_win (float): Average win percentage
        avg_loss (float): Average loss percentage (should be negative)
        
    Returns:
        float: Kelly percentage (as decimal)
    """
    try:
        if avg_loss == 0:
            return 0.01  # Conservative default
        
        # Convert to decimal if needed
        if win_rate > 1:
            win_rate = win_rate / 100
        if avg_win > 1:
            avg_win = avg_win / 100
        if avg_loss > 1:
            avg_loss = avg_loss / 100
        
        kelly = win_rate - ((1 - win_rate) * avg_win / abs(avg_loss))
        return max(0.001, min(0.05, kelly))  # Cap between 0.1% and 5%
        
    except Exception as e:
        logger.error(f"Error in Kelly criterion calculation: {str(e)}")
        return 0.01