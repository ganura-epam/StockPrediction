"""
Backtesting engine for stock prediction models.

This module provides walk-forward validation, trading simulation,
position sizing, and performance metrics calculation.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from datetime import datetime


@dataclass
class BacktestConfig:
    """Configuration for backtesting."""
    initial_capital: float = 100000.0
    transaction_cost: float = 0.001  # 0.1% per trade
    position_size: float = 0.95  # Use 95% of capital
    stop_loss: Optional[float] = None  # Stop loss percentage
    take_profit: Optional[float] = None  # Take profit percentage
    risk_per_trade: float = 0.02  # Risk 2% of capital per trade
    min_prediction_threshold: float = 0.01  # Minimum 1% predicted move to trade


@dataclass
class Trade:
    """Represents a single trade."""
    entry_date: datetime
    exit_date: datetime
    entry_price: float
    exit_price: float
    shares: int
    side: str  # 'long' or 'short'
    pnl: float
    return_pct: float
    exit_reason: str  # 'signal', 'stop_loss', 'take_profit'


class Backtester:
    """Backtesting engine with walk-forward validation."""

    def __init__(self, config: BacktestConfig = None):
        """
        Initialize backtester.

        Args:
            config: Backtesting configuration
        """
        self.config = config or BacktestConfig()
        self.trades: List[Trade] = []
        self.equity_curve: List[float] = []
        self.positions: List[Dict] = []

    def calculate_position_size(
        self,
        capital: float,
        entry_price: float,
        stop_loss_price: Optional[float] = None
    ) -> int:
        """
        Calculate position size based on risk management.

        Args:
            capital: Available capital
            entry_price: Entry price
            stop_loss_price: Stop loss price (optional)

        Returns:
            Number of shares to buy
        """
        # Use fixed position sizing if no stop loss
        if stop_loss_price is None:
            position_value = capital * self.config.position_size
            shares = int(position_value / entry_price)
            return shares

        # Risk-based position sizing
        risk_amount = capital * self.config.risk_per_trade
        price_risk = abs(entry_price - stop_loss_price)

        if price_risk == 0:
            position_value = capital * self.config.position_size
            shares = int(position_value / entry_price)
        else:
            shares = int(risk_amount / price_risk)

        # Ensure we don't exceed max position size
        max_shares = int((capital * self.config.position_size) / entry_price)
        return min(shares, max_shares)

    def generate_signals(
        self,
        actual_prices: np.ndarray,
        predicted_prices: np.ndarray
    ) -> np.ndarray:
        """
        Generate trading signals from predictions.

        Args:
            actual_prices: Actual prices
            predicted_prices: Predicted prices

        Returns:
            Array of signals: 1 (buy), -1 (sell), 0 (hold)
        """
        signals = np.zeros(len(predicted_prices))

        for i in range(1, len(predicted_prices)):
            if i >= len(actual_prices):
                break

            current_price = actual_prices[i - 1]
            predicted_return = (predicted_prices[i] - current_price) / current_price

            # Generate signal based on predicted return
            if predicted_return > self.config.min_prediction_threshold:
                signals[i] = 1  # Buy signal
            elif predicted_return < -self.config.min_prediction_threshold:
                signals[i] = -1  # Sell signal
            else:
                signals[i] = 0  # Hold

        return signals

    def simulate_trading(
        self,
        dates: pd.DatetimeIndex,
        prices: np.ndarray,
        signals: np.ndarray
    ) -> Dict:
        """
        Simulate trading based on signals.

        Args:
            dates: DateTime index
            prices: Price series
            signals: Trading signals

        Returns:
            Dictionary with simulation results
        """
        capital = self.config.initial_capital
        position = 0  # Current position (0 = no position)
        entry_price = 0
        entry_date = None
        shares = 0

        self.trades = []
        self.equity_curve = [capital]
        self.positions = []

        for i in range(len(signals)):
            current_price = prices[i]
            current_date = dates[i]
            signal = signals[i]

            # Check for stop loss or take profit if in position
            if position != 0:
                if self.config.stop_loss is not None:
                    stop_loss_price = entry_price * (1 - self.config.stop_loss) if position > 0 else entry_price * (1 + self.config.stop_loss)
                    if (position > 0 and current_price <= stop_loss_price) or (position < 0 and current_price >= stop_loss_price):
                        # Exit on stop loss
                        pnl = (current_price - entry_price) * shares * position
                        transaction_cost = current_price * shares * self.config.transaction_cost
                        pnl -= transaction_cost
                        capital += pnl

                        self.trades.append(Trade(
                            entry_date=entry_date,
                            exit_date=current_date,
                            entry_price=entry_price,
                            exit_price=current_price,
                            shares=shares,
                            side='long' if position > 0 else 'short',
                            pnl=pnl,
                            return_pct=(current_price - entry_price) / entry_price * 100 * position,
                            exit_reason='stop_loss'
                        ))

                        position = 0
                        shares = 0

                if self.config.take_profit is not None and position != 0:
                    take_profit_price = entry_price * (1 + self.config.take_profit) if position > 0 else entry_price * (1 - self.config.take_profit)
                    if (position > 0 and current_price >= take_profit_price) or (position < 0 and current_price <= take_profit_price):
                        # Exit on take profit
                        pnl = (current_price - entry_price) * shares * position
                        transaction_cost = current_price * shares * self.config.transaction_cost
                        pnl -= transaction_cost
                        capital += pnl

                        self.trades.append(Trade(
                            entry_date=entry_date,
                            exit_date=current_date,
                            entry_price=entry_price,
                            exit_price=current_price,
                            shares=shares,
                            side='long' if position > 0 else 'short',
                            pnl=pnl,
                            return_pct=(current_price - entry_price) / entry_price * 100 * position,
                            exit_reason='take_profit'
                        ))

                        position = 0
                        shares = 0

            # Process signals
            if signal == 1 and position <= 0:  # Buy signal
                # Close short position if any
                if position < 0:
                    pnl = (current_price - entry_price) * shares * position
                    transaction_cost = current_price * shares * self.config.transaction_cost
                    pnl -= transaction_cost
                    capital += pnl

                    self.trades.append(Trade(
                        entry_date=entry_date,
                        exit_date=current_date,
                        entry_price=entry_price,
                        exit_price=current_price,
                        shares=shares,
                        side='short',
                        pnl=pnl,
                        return_pct=(entry_price - current_price) / entry_price * 100,
                        exit_reason='signal'
                    ))

                # Open long position
                stop_loss_price = current_price * (1 - self.config.stop_loss) if self.config.stop_loss else None
                shares = self.calculate_position_size(capital, current_price, stop_loss_price)

                if shares > 0:
                    transaction_cost = current_price * shares * self.config.transaction_cost
                    capital -= (current_price * shares + transaction_cost)
                    position = 1
                    entry_price = current_price
                    entry_date = current_date

            elif signal == -1 and position >= 0:  # Sell signal
                # Close long position if any
                if position > 0:
                    pnl = (current_price - entry_price) * shares
                    transaction_cost = current_price * shares * self.config.transaction_cost
                    pnl -= transaction_cost
                    capital += pnl

                    self.trades.append(Trade(
                        entry_date=entry_date,
                        exit_date=current_date,
                        entry_price=entry_price,
                        exit_price=current_price,
                        shares=shares,
                        side='long',
                        pnl=pnl,
                        return_pct=(current_price - entry_price) / entry_price * 100,
                        exit_reason='signal'
                    ))

                    position = 0
                    shares = 0

            # Update equity curve
            current_equity = capital
            if position != 0:
                current_equity += current_price * shares * position

            self.equity_curve.append(current_equity)
            self.positions.append({
                'date': current_date,
                'position': position,
                'shares': shares,
                'price': current_price,
                'equity': current_equity
            })

        # Close any open positions at the end
        if position != 0:
            final_price = prices[-1]
            pnl = (final_price - entry_price) * shares * position
            transaction_cost = final_price * shares * self.config.transaction_cost
            pnl -= transaction_cost
            capital += pnl

            self.trades.append(Trade(
                entry_date=entry_date,
                exit_date=dates[-1],
                entry_price=entry_price,
                exit_price=final_price,
                shares=shares,
                side='long' if position > 0 else 'short',
                pnl=pnl,
                return_pct=(final_price - entry_price) / entry_price * 100 * position,
                exit_reason='end_of_period'
            ))

        return {
            'final_capital': capital,
            'trades': self.trades,
            'equity_curve': self.equity_curve,
            'positions': self.positions
        }

    def calculate_metrics(self) -> Dict:
        """
        Calculate performance metrics.

        Returns:
            Dictionary of performance metrics
        """
        if not self.trades:
            return {
                'total_return': 0.0,
                'total_return_pct': 0.0,
                'num_trades': 0,
                'win_rate': 0.0,
                'avg_win': 0.0,
                'avg_loss': 0.0,
                'profit_factor': 0.0,
                'sharpe_ratio': 0.0,
                'max_drawdown': 0.0,
                'max_drawdown_pct': 0.0
            }

        # Basic metrics
        total_pnl = sum(trade.pnl for trade in self.trades)
        total_return_pct = (self.equity_curve[-1] - self.equity_curve[0]) / self.equity_curve[0] * 100

        # Win/loss metrics
        winning_trades = [t for t in self.trades if t.pnl > 0]
        losing_trades = [t for t in self.trades if t.pnl < 0]

        num_trades = len(self.trades)
        win_rate = len(winning_trades) / num_trades * 100 if num_trades > 0 else 0

        avg_win = np.mean([t.pnl for t in winning_trades]) if winning_trades else 0
        avg_loss = np.mean([t.pnl for t in losing_trades]) if losing_trades else 0

        total_wins = sum(t.pnl for t in winning_trades)
        total_losses = abs(sum(t.pnl for t in losing_trades))
        profit_factor = total_wins / total_losses if total_losses > 0 else 0

        # Sharpe ratio (annualized)
        equity_returns = np.diff(self.equity_curve) / np.array(self.equity_curve[:-1])
        sharpe_ratio = np.sqrt(252) * np.mean(equity_returns) / np.std(equity_returns) if len(equity_returns) > 0 and np.std(equity_returns) > 0 else 0

        # Maximum drawdown
        equity_array = np.array(self.equity_curve)
        running_max = np.maximum.accumulate(equity_array)
        drawdowns = (equity_array - running_max) / running_max
        max_drawdown_pct = np.min(drawdowns) * 100
        max_drawdown = np.min(equity_array - running_max)

        return {
            'total_return': total_pnl,
            'total_return_pct': total_return_pct,
            'num_trades': num_trades,
            'win_rate': win_rate,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'profit_factor': profit_factor,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'max_drawdown_pct': max_drawdown_pct,
            'num_winning_trades': len(winning_trades),
            'num_losing_trades': len(losing_trades)
        }

    def run_backtest(
        self,
        dates: pd.DatetimeIndex,
        actual_prices: np.ndarray,
        predicted_prices: np.ndarray
    ) -> Dict:
        """
        Run complete backtest.

        Args:
            dates: DateTime index
            actual_prices: Actual prices
            predicted_prices: Predicted prices

        Returns:
            Dictionary with backtest results
        """
        # Generate signals
        signals = self.generate_signals(actual_prices, predicted_prices)

        # Simulate trading
        simulation_results = self.simulate_trading(dates, actual_prices, signals)

        # Calculate metrics
        metrics = self.calculate_metrics()

        return {
            **simulation_results,
            'metrics': metrics,
            'signals': signals
        }

    def generate_report(self, results: Dict) -> str:
        """
        Generate backtest report.

        Args:
            results: Backtest results

        Returns:
            Formatted report string
        """
        metrics = results['metrics']

        report = "=" * 60 + "\n"
        report += "BACKTEST PERFORMANCE REPORT\n"
        report += "=" * 60 + "\n\n"

        report += f"Initial Capital: ${self.config.initial_capital:,.2f}\n"
        report += f"Final Capital: ${results['final_capital']:,.2f}\n"
        report += f"Total Return: ${metrics['total_return']:,.2f} ({metrics['total_return_pct']:.2f}%)\n\n"

        report += "Trading Statistics:\n"
        report += "-" * 60 + "\n"
        report += f"Total Trades: {metrics['num_trades']}\n"
        report += f"Winning Trades: {metrics['num_winning_trades']}\n"
        report += f"Losing Trades: {metrics['num_losing_trades']}\n"
        report += f"Win Rate: {metrics['win_rate']:.2f}%\n"
        report += f"Average Win: ${metrics['avg_win']:,.2f}\n"
        report += f"Average Loss: ${metrics['avg_loss']:,.2f}\n"
        report += f"Profit Factor: {metrics['profit_factor']:.2f}\n\n"

        report += "Risk Metrics:\n"
        report += "-" * 60 + "\n"
        report += f"Sharpe Ratio: {metrics['sharpe_ratio']:.2f}\n"
        report += f"Max Drawdown: ${metrics['max_drawdown']:,.2f} ({metrics['max_drawdown_pct']:.2f}%)\n\n"

        report += "Configuration:\n"
        report += "-" * 60 + "\n"
        report += f"Transaction Cost: {self.config.transaction_cost * 100:.2f}%\n"
        report += f"Position Size: {self.config.position_size * 100:.2f}%\n"
        report += f"Risk Per Trade: {self.config.risk_per_trade * 100:.2f}%\n"

        if self.config.stop_loss:
            report += f"Stop Loss: {self.config.stop_loss * 100:.2f}%\n"
        if self.config.take_profit:
            report += f"Take Profit: {self.config.take_profit * 100:.2f}%\n"

        report += "=" * 60 + "\n"

        return report
