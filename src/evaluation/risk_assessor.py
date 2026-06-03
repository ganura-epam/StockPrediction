"""
Risk assessment module for stock prediction models.

This module provides comprehensive risk metrics including VaR, CVaR,
volatility measures, and various risk-adjusted performance ratios.
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple
from scipy import stats


class RiskAssessor:
    """Risk assessment and calculation of risk metrics."""

    def __init__(self, risk_free_rate: float = 0.02):
        """
        Initialize risk assessor.

        Args:
            risk_free_rate: Annual risk-free rate (default: 2%)
        """
        self.risk_free_rate = risk_free_rate

    def calculate_returns(self, prices: np.ndarray) -> np.ndarray:
        """
        Calculate returns from price series.

        Args:
            prices: Array of prices

        Returns:
            Array of returns
        """
        return np.diff(prices) / prices[:-1]

    def calculate_var(
        self,
        returns: np.ndarray,
        confidence_level: float = 0.95,
        method: str = 'historical'
    ) -> float:
        """
        Calculate Value at Risk (VaR).

        Args:
            returns: Array of returns
            confidence_level: Confidence level (default: 0.95)
            method: 'historical', 'parametric', or 'monte_carlo'

        Returns:
            VaR value
        """
        if method == 'historical':
            # Historical VaR
            var = np.percentile(returns, (1 - confidence_level) * 100)

        elif method == 'parametric':
            # Parametric VaR (assumes normal distribution)
            mu = np.mean(returns)
            sigma = np.std(returns)
            var = stats.norm.ppf(1 - confidence_level, mu, sigma)

        elif method == 'monte_carlo':
            # Monte Carlo VaR
            mu = np.mean(returns)
            sigma = np.std(returns)
            simulations = np.random.normal(mu, sigma, 10000)
            var = np.percentile(simulations, (1 - confidence_level) * 100)

        else:
            raise ValueError(f"Unknown method: {method}")

        return var

    def calculate_cvar(
        self,
        returns: np.ndarray,
        confidence_level: float = 0.95
    ) -> float:
        """
        Calculate Conditional Value at Risk (CVaR/Expected Shortfall).

        CVaR is the expected loss given that the loss exceeds VaR.

        Args:
            returns: Array of returns
            confidence_level: Confidence level (default: 0.95)

        Returns:
            CVaR value
        """
        var = self.calculate_var(returns, confidence_level, method='historical')
        cvar = np.mean(returns[returns <= var])
        return cvar

    def calculate_rolling_volatility(
        self,
        returns: np.ndarray,
        window: int = 21
    ) -> np.ndarray:
        """
        Calculate rolling volatility (annualized).

        Args:
            returns: Array of returns
            window: Rolling window size (default: 21 trading days)

        Returns:
            Array of rolling volatility values
        """
        rolling_vol = pd.Series(returns).rolling(window=window).std() * np.sqrt(252)
        return rolling_vol.values

    def calculate_sharpe_ratio(
        self,
        returns: np.ndarray,
        periods_per_year: int = 252
    ) -> float:
        """
        Calculate Sharpe ratio (annualized).

        Args:
            returns: Array of returns
            periods_per_year: Number of periods per year (default: 252 for daily)

        Returns:
            Sharpe ratio
        """
        excess_returns = returns - self.risk_free_rate / periods_per_year

        if len(excess_returns) == 0 or np.std(excess_returns) == 0:
            return 0.0

        sharpe = np.sqrt(periods_per_year) * np.mean(excess_returns) / np.std(excess_returns)
        return sharpe

    def calculate_sortino_ratio(
        self,
        returns: np.ndarray,
        periods_per_year: int = 252,
        target_return: float = 0.0
    ) -> float:
        """
        Calculate Sortino ratio (annualized).

        Sortino ratio uses downside deviation instead of standard deviation.

        Args:
            returns: Array of returns
            periods_per_year: Number of periods per year
            target_return: Target return threshold

        Returns:
            Sortino ratio
        """
        excess_returns = returns - self.risk_free_rate / periods_per_year
        downside_returns = returns[returns < target_return]

        if len(downside_returns) == 0 or np.std(downside_returns) == 0:
            return 0.0

        downside_std = np.std(downside_returns)
        sortino = np.sqrt(periods_per_year) * np.mean(excess_returns) / downside_std
        return sortino

    def calculate_calmar_ratio(
        self,
        returns: np.ndarray,
        periods_per_year: int = 252
    ) -> float:
        """
        Calculate Calmar ratio (annualized).

        Calmar ratio is the ratio of annualized return to maximum drawdown.

        Args:
            returns: Array of returns
            periods_per_year: Number of periods per year

        Returns:
            Calmar ratio
        """
        # Annualized return
        total_return = np.prod(1 + returns) - 1
        num_periods = len(returns)
        annualized_return = (1 + total_return) ** (periods_per_year / num_periods) - 1

        # Maximum drawdown
        cumulative = np.cumprod(1 + returns)
        running_max = np.maximum.accumulate(cumulative)
        drawdowns = (cumulative - running_max) / running_max
        max_drawdown = abs(np.min(drawdowns))

        if max_drawdown == 0:
            return 0.0

        calmar = annualized_return / max_drawdown
        return calmar

    def calculate_max_drawdown(
        self,
        prices: np.ndarray
    ) -> Tuple[float, float, int, int]:
        """
        Calculate maximum drawdown.

        Args:
            prices: Array of prices

        Returns:
            Tuple of (max_drawdown_value, max_drawdown_pct, peak_idx, trough_idx)
        """
        running_max = np.maximum.accumulate(prices)
        drawdowns = prices - running_max
        drawdowns_pct = drawdowns / running_max

        max_dd_idx = np.argmin(drawdowns_pct)
        max_dd_pct = drawdowns_pct[max_dd_idx]
        max_dd_value = drawdowns[max_dd_idx]

        # Find peak before the trough
        peak_idx = np.argmax(prices[:max_dd_idx + 1]) if max_dd_idx > 0 else 0

        return max_dd_value, max_dd_pct, peak_idx, max_dd_idx

    def calculate_beta(
        self,
        asset_returns: np.ndarray,
        market_returns: np.ndarray
    ) -> float:
        """
        Calculate beta (systematic risk).

        Args:
            asset_returns: Returns of the asset
            market_returns: Returns of the market benchmark

        Returns:
            Beta value
        """
        if len(asset_returns) != len(market_returns):
            raise ValueError("Asset and market returns must have same length")

        covariance = np.cov(asset_returns, market_returns)[0, 1]
        market_variance = np.var(market_returns)

        if market_variance == 0:
            return 0.0

        beta = covariance / market_variance
        return beta

    def calculate_alpha(
        self,
        asset_returns: np.ndarray,
        market_returns: np.ndarray,
        periods_per_year: int = 252
    ) -> float:
        """
        Calculate alpha (excess return over CAPM expected return).

        Args:
            asset_returns: Returns of the asset
            market_returns: Returns of the market benchmark
            periods_per_year: Number of periods per year

        Returns:
            Alpha value (annualized)
        """
        beta = self.calculate_beta(asset_returns, market_returns)

        # Annualized returns
        asset_return = np.mean(asset_returns) * periods_per_year
        market_return = np.mean(market_returns) * periods_per_year

        # CAPM expected return
        expected_return = self.risk_free_rate + beta * (market_return - self.risk_free_rate)

        # Alpha
        alpha = asset_return - expected_return
        return alpha

    def stress_test(
        self,
        returns: np.ndarray,
        scenarios: Dict[str, float]
    ) -> Dict[str, float]:
        """
        Perform stress testing with various market scenarios.

        Args:
            returns: Array of returns
            scenarios: Dictionary of scenario names and their impact multipliers
                      Example: {'market_crash': -0.3, 'recovery': 0.2}

        Returns:
            Dictionary of scenario results
        """
        results = {}

        for scenario_name, impact in scenarios.items():
            # Apply scenario impact to returns
            stressed_returns = returns * (1 + impact)

            # Calculate metrics under stress
            results[scenario_name] = {
                'total_return': np.prod(1 + stressed_returns) - 1,
                'volatility': np.std(stressed_returns) * np.sqrt(252),
                'sharpe_ratio': self.calculate_sharpe_ratio(stressed_returns),
                'max_drawdown': self.calculate_max_drawdown(np.cumprod(1 + stressed_returns))[1],
                'var_95': self.calculate_var(stressed_returns, 0.95),
                'cvar_95': self.calculate_cvar(stressed_returns, 0.95)
            }

        return results

    def calculate_information_ratio(
        self,
        portfolio_returns: np.ndarray,
        benchmark_returns: np.ndarray,
        periods_per_year: int = 252
    ) -> float:
        """
        Calculate Information Ratio.

        Args:
            portfolio_returns: Portfolio returns
            benchmark_returns: Benchmark returns
            periods_per_year: Number of periods per year

        Returns:
            Information ratio
        """
        if len(portfolio_returns) != len(benchmark_returns):
            raise ValueError("Portfolio and benchmark returns must have same length")

        active_returns = portfolio_returns - benchmark_returns
        tracking_error = np.std(active_returns) * np.sqrt(periods_per_year)

        if tracking_error == 0:
            return 0.0

        active_return = np.mean(active_returns) * periods_per_year
        information_ratio = active_return / tracking_error

        return information_ratio

    def calculate_tail_ratio(
        self,
        returns: np.ndarray,
        percentile: float = 0.95
    ) -> float:
        """
        Calculate tail ratio (ratio of right tail to left tail).

        Args:
            returns: Array of returns
            percentile: Percentile for tail calculation

        Returns:
            Tail ratio
        """
        right_tail = np.abs(np.percentile(returns, percentile * 100))
        left_tail = np.abs(np.percentile(returns, (1 - percentile) * 100))

        if left_tail == 0:
            return 0.0

        tail_ratio = right_tail / left_tail
        return tail_ratio

    def generate_risk_report(
        self,
        prices: np.ndarray,
        benchmark_prices: Optional[np.ndarray] = None
    ) -> Dict:
        """
        Generate comprehensive risk assessment report.

        Args:
            prices: Asset prices
            benchmark_prices: Benchmark prices (optional)

        Returns:
            Dictionary of risk metrics
        """
        returns = self.calculate_returns(prices)

        # Basic statistics
        total_return = (prices[-1] - prices[0]) / prices[0]
        annualized_return = (1 + total_return) ** (252 / len(prices)) - 1
        volatility = np.std(returns) * np.sqrt(252)

        # Risk metrics
        var_95 = self.calculate_var(returns, 0.95)
        var_99 = self.calculate_var(returns, 0.99)
        cvar_95 = self.calculate_cvar(returns, 0.95)
        cvar_99 = self.calculate_cvar(returns, 0.99)

        # Performance ratios
        sharpe = self.calculate_sharpe_ratio(returns)
        sortino = self.calculate_sortino_ratio(returns)
        calmar = self.calculate_calmar_ratio(returns)

        # Drawdown
        max_dd_value, max_dd_pct, peak_idx, trough_idx = self.calculate_max_drawdown(prices)

        # Tail ratio
        tail_ratio = self.calculate_tail_ratio(returns)

        report = {
            'return_metrics': {
                'total_return': total_return,
                'annualized_return': annualized_return,
                'volatility': volatility
            },
            'var_metrics': {
                'var_95': var_95,
                'var_99': var_99,
                'cvar_95': cvar_95,
                'cvar_99': cvar_99
            },
            'performance_ratios': {
                'sharpe_ratio': sharpe,
                'sortino_ratio': sortino,
                'calmar_ratio': calmar
            },
            'drawdown_metrics': {
                'max_drawdown_value': max_dd_value,
                'max_drawdown_pct': max_dd_pct,
                'peak_index': peak_idx,
                'trough_index': trough_idx
            },
            'other_metrics': {
                'tail_ratio': tail_ratio,
                'skewness': stats.skew(returns),
                'kurtosis': stats.kurtosis(returns)
            }
        }

        # Add benchmark comparison if provided
        if benchmark_prices is not None:
            benchmark_returns = self.calculate_returns(benchmark_prices)

            # Ensure same length
            min_len = min(len(returns), len(benchmark_returns))
            returns_aligned = returns[:min_len]
            benchmark_returns_aligned = benchmark_returns[:min_len]

            beta = self.calculate_beta(returns_aligned, benchmark_returns_aligned)
            alpha = self.calculate_alpha(returns_aligned, benchmark_returns_aligned)
            info_ratio = self.calculate_information_ratio(returns_aligned, benchmark_returns_aligned)

            report['benchmark_metrics'] = {
                'beta': beta,
                'alpha': alpha,
                'information_ratio': info_ratio
            }

        return report

    def format_risk_report(self, report: Dict) -> str:
        """
        Format risk report as readable string.

        Args:
            report: Risk report dictionary

        Returns:
            Formatted report string
        """
        output = "=" * 60 + "\n"
        output += "RISK ASSESSMENT REPORT\n"
        output += "=" * 60 + "\n\n"

        # Return metrics
        output += "Return Metrics:\n"
        output += "-" * 60 + "\n"
        rm = report['return_metrics']
        output += f"Total Return: {rm['total_return']*100:.2f}%\n"
        output += f"Annualized Return: {rm['annualized_return']*100:.2f}%\n"
        output += f"Annualized Volatility: {rm['volatility']*100:.2f}%\n\n"

        # VaR metrics
        output += "Value at Risk (VaR):\n"
        output += "-" * 60 + "\n"
        var = report['var_metrics']
        output += f"VaR (95%): {var['var_95']*100:.2f}%\n"
        output += f"VaR (99%): {var['var_99']*100:.2f}%\n"
        output += f"CVaR (95%): {var['cvar_95']*100:.2f}%\n"
        output += f"CVaR (99%): {var['cvar_99']*100:.2f}%\n\n"

        # Performance ratios
        output += "Performance Ratios:\n"
        output += "-" * 60 + "\n"
        pr = report['performance_ratios']
        output += f"Sharpe Ratio: {pr['sharpe_ratio']:.3f}\n"
        output += f"Sortino Ratio: {pr['sortino_ratio']:.3f}\n"
        output += f"Calmar Ratio: {pr['calmar_ratio']:.3f}\n\n"

        # Drawdown
        output += "Drawdown Analysis:\n"
        output += "-" * 60 + "\n"
        dd = report['drawdown_metrics']
        output += f"Max Drawdown: {dd['max_drawdown_pct']*100:.2f}%\n"
        output += f"Max Drawdown Value: ${dd['max_drawdown_value']:.2f}\n\n"

        # Other metrics
        output += "Distribution Metrics:\n"
        output += "-" * 60 + "\n"
        om = report['other_metrics']
        output += f"Tail Ratio: {om['tail_ratio']:.3f}\n"
        output += f"Skewness: {om['skewness']:.3f}\n"
        output += f"Kurtosis: {om['kurtosis']:.3f}\n\n"

        # Benchmark metrics if available
        if 'benchmark_metrics' in report:
            output += "Benchmark Comparison:\n"
            output += "-" * 60 + "\n"
            bm = report['benchmark_metrics']
            output += f"Beta: {bm['beta']:.3f}\n"
            output += f"Alpha: {bm['alpha']*100:.2f}%\n"
            output += f"Information Ratio: {bm['information_ratio']:.3f}\n\n"

        output += "=" * 60 + "\n"

        return output
