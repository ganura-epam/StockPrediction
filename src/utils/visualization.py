"""
Visualization utilities using Plotly for interactive charts.

This module provides functions for creating various stock market
visualizations including candlestick charts, predictions, and performance metrics.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Optional, List, Dict, Tuple


def plot_candlestick(
    df: pd.DataFrame,
    title: str = "Stock Price",
    height: int = 600
) -> go.Figure:
    """
    Create candlestick chart.

    Args:
        df: DataFrame with columns: Date, Open, High, Low, Close, Volume
        title: Chart title
        height: Chart height in pixels

    Returns:
        Plotly figure
    """
    # Create subplots with secondary y-axis for volume
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.7, 0.3],
        subplot_titles=(title, 'Volume')
    )

    # Candlestick chart
    fig.add_trace(
        go.Candlestick(
            x=df.index if isinstance(df.index, pd.DatetimeIndex) else df['Date'],
            open=df['Open'],
            high=df['High'],
            low=df['Low'],
            close=df['Close'],
            name='OHLC'
        ),
        row=1, col=1
    )

    # Volume bar chart
    colors = ['red' if close < open_ else 'green'
              for close, open_ in zip(df['Close'], df['Open'])]

    fig.add_trace(
        go.Bar(
            x=df.index if isinstance(df.index, pd.DatetimeIndex) else df['Date'],
            y=df['Volume'],
            name='Volume',
            marker_color=colors,
            showlegend=False
        ),
        row=2, col=1
    )

    # Update layout
    fig.update_layout(
        height=height,
        xaxis_rangeslider_visible=False,
        hovermode='x unified'
    )

    fig.update_xaxes(title_text="Date", row=2, col=1)
    fig.update_yaxes(title_text="Price", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)

    return fig


def plot_prediction_with_confidence(
    dates: pd.DatetimeIndex,
    actual: np.ndarray,
    predicted: np.ndarray,
    lower_bound: Optional[np.ndarray] = None,
    upper_bound: Optional[np.ndarray] = None,
    title: str = "Price Prediction with Confidence Bands",
    height: int = 600
) -> go.Figure:
    """
    Plot actual vs predicted prices with confidence bands.

    Args:
        dates: DateTime index
        actual: Actual prices
        predicted: Predicted prices
        lower_bound: Lower confidence bound (optional)
        upper_bound: Upper confidence bound (optional)
        title: Chart title
        height: Chart height

    Returns:
        Plotly figure
    """
    fig = go.Figure()

    # Actual prices
    fig.add_trace(go.Scatter(
        x=dates,
        y=actual,
        mode='lines',
        name='Actual',
        line=dict(color='blue', width=2)
    ))

    # Predicted prices
    fig.add_trace(go.Scatter(
        x=dates,
        y=predicted,
        mode='lines',
        name='Predicted',
        line=dict(color='red', width=2, dash='dash')
    ))

    # Confidence bands
    if lower_bound is not None and upper_bound is not None:
        fig.add_trace(go.Scatter(
            x=dates,
            y=upper_bound,
            mode='lines',
            line=dict(width=0),
            showlegend=False,
            hoverinfo='skip'
        ))

        fig.add_trace(go.Scatter(
            x=dates,
            y=lower_bound,
            mode='lines',
            line=dict(width=0),
            fillcolor='rgba(255, 0, 0, 0.2)',
            fill='tonexty',
            name='95% Confidence',
            hoverinfo='skip'
        ))

    fig.update_layout(
        title=title,
        xaxis_title='Date',
        yaxis_title='Price',
        height=height,
        hovermode='x unified',
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )

    return fig


def plot_actual_vs_predicted_scatter(
    actual: np.ndarray,
    predicted: np.ndarray,
    title: str = "Actual vs Predicted Prices",
    height: int = 600
) -> go.Figure:
    """
    Create scatter plot of actual vs predicted values.

    Args:
        actual: Actual prices
        predicted: Predicted prices
        title: Chart title
        height: Chart height

    Returns:
        Plotly figure
    """
    fig = go.Figure()

    # Scatter plot
    fig.add_trace(go.Scatter(
        x=actual,
        y=predicted,
        mode='markers',
        name='Predictions',
        marker=dict(
            size=8,
            color=np.abs(actual - predicted),
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title="Absolute Error")
        )
    ))

    # Perfect prediction line (45-degree line)
    min_val = min(actual.min(), predicted.min())
    max_val = max(actual.max(), predicted.max())
    fig.add_trace(go.Scatter(
        x=[min_val, max_val],
        y=[min_val, max_val],
        mode='lines',
        name='Perfect Prediction',
        line=dict(color='red', dash='dash', width=2)
    ))

    # Calculate R²
    correlation_matrix = np.corrcoef(actual, predicted)
    r_squared = correlation_matrix[0, 1] ** 2

    fig.update_layout(
        title=f"{title}<br>R² = {r_squared:.4f}",
        xaxis_title='Actual Price',
        yaxis_title='Predicted Price',
        height=height,
        showlegend=True
    )

    return fig


def plot_training_history(
    history: Dict,
    title: str = "Training History",
    height: int = 500
) -> go.Figure:
    """
    Plot model training history.

    Args:
        history: Dictionary with 'loss' and optionally 'val_loss' keys
        title: Chart title
        height: Chart height

    Returns:
        Plotly figure
    """
    fig = go.Figure()

    epochs = list(range(1, len(history['loss']) + 1))

    # Training loss
    fig.add_trace(go.Scatter(
        x=epochs,
        y=history['loss'],
        mode='lines',
        name='Training Loss',
        line=dict(color='blue', width=2)
    ))

    # Validation loss
    if 'val_loss' in history:
        fig.add_trace(go.Scatter(
            x=epochs,
            y=history['val_loss'],
            mode='lines',
            name='Validation Loss',
            line=dict(color='red', width=2, dash='dash')
        ))

    fig.update_layout(
        title=title,
        xaxis_title='Epoch',
        yaxis_title='Loss',
        height=height,
        hovermode='x unified',
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )

    return fig


def plot_risk_metrics(
    equity_curve: np.ndarray,
    dates: pd.DatetimeIndex,
    title: str = "Portfolio Performance",
    height: int = 700
) -> go.Figure:
    """
    Plot risk metrics including equity curve and drawdown.

    Args:
        equity_curve: Array of portfolio values over time
        dates: DateTime index
        title: Chart title
        height: Chart height

    Returns:
        Plotly figure
    """
    # Create subplots
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.1,
        subplot_titles=('Equity Curve', 'Drawdown'),
        row_heights=[0.6, 0.4]
    )

    # Equity curve
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=equity_curve,
            mode='lines',
            name='Portfolio Value',
            line=dict(color='blue', width=2),
            fill='tozeroy',
            fillcolor='rgba(0, 0, 255, 0.1)'
        ),
        row=1, col=1
    )

    # Calculate drawdown
    running_max = np.maximum.accumulate(equity_curve)
    drawdown = (equity_curve - running_max) / running_max * 100

    # Drawdown plot
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=drawdown,
            mode='lines',
            name='Drawdown %',
            line=dict(color='red', width=2),
            fill='tozeroy',
            fillcolor='rgba(255, 0, 0, 0.2)'
        ),
        row=2, col=1
    )

    # Update layout
    fig.update_xaxes(title_text="Date", row=2, col=1)
    fig.update_yaxes(title_text="Value ($)", row=1, col=1)
    fig.update_yaxes(title_text="Drawdown (%)", row=2, col=1)

    fig.update_layout(
        title=title,
        height=height,
        hovermode='x unified',
        showlegend=True
    )

    return fig


def plot_returns_distribution(
    returns: np.ndarray,
    title: str = "Returns Distribution",
    height: int = 500
) -> go.Figure:
    """
    Plot histogram of returns with normal distribution overlay.

    Args:
        returns: Array of returns
        title: Chart title
        height: Chart height

    Returns:
        Plotly figure
    """
    fig = go.Figure()

    # Histogram
    fig.add_trace(go.Histogram(
        x=returns * 100,  # Convert to percentage
        name='Returns',
        nbinsx=50,
        histnorm='probability density',
        marker_color='lightblue',
        opacity=0.7
    ))

    # Normal distribution overlay
    mu = np.mean(returns) * 100
    sigma = np.std(returns) * 100
    x_range = np.linspace(returns.min() * 100, returns.max() * 100, 100)
    y_normal = (1 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x_range - mu) / sigma) ** 2)

    fig.add_trace(go.Scatter(
        x=x_range,
        y=y_normal,
        mode='lines',
        name='Normal Distribution',
        line=dict(color='red', width=2)
    ))

    fig.update_layout(
        title=f"{title}<br>Mean: {mu:.2f}%, Std: {sigma:.2f}%",
        xaxis_title='Returns (%)',
        yaxis_title='Probability Density',
        height=height,
        showlegend=True
    )

    return fig


def plot_feature_importance(
    features: List[str],
    importance: np.ndarray,
    title: str = "Feature Importance",
    height: int = 600
) -> go.Figure:
    """
    Plot feature importance as horizontal bar chart.

    Args:
        features: List of feature names
        importance: Array of importance values
        title: Chart title
        height: Chart height

    Returns:
        Plotly figure
    """
    # Sort by importance
    sorted_idx = np.argsort(importance)
    sorted_features = [features[i] for i in sorted_idx]
    sorted_importance = importance[sorted_idx]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=sorted_importance,
        y=sorted_features,
        orientation='h',
        marker=dict(
            color=sorted_importance,
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title="Importance")
        )
    ))

    fig.update_layout(
        title=title,
        xaxis_title='Importance',
        yaxis_title='Feature',
        height=height,
        showlegend=False
    )

    return fig


def plot_correlation_matrix(
    df: pd.DataFrame,
    title: str = "Feature Correlation Matrix",
    height: int = 700
) -> go.Figure:
    """
    Plot correlation matrix as heatmap.

    Args:
        df: DataFrame with features
        title: Chart title
        height: Chart height

    Returns:
        Plotly figure
    """
    corr_matrix = df.corr()

    fig = go.Figure(data=go.Heatmap(
        z=corr_matrix.values,
        x=corr_matrix.columns,
        y=corr_matrix.columns,
        colorscale='RdBu',
        zmid=0,
        text=np.round(corr_matrix.values, 2),
        texttemplate='%{text}',
        textfont={"size": 10},
        colorbar=dict(title="Correlation")
    ))

    fig.update_layout(
        title=title,
        height=height,
        xaxis_title='',
        yaxis_title=''
    )

    return fig


def plot_rolling_metrics(
    dates: pd.DatetimeIndex,
    prices: np.ndarray,
    sma_20: Optional[np.ndarray] = None,
    sma_50: Optional[np.ndarray] = None,
    bollinger_upper: Optional[np.ndarray] = None,
    bollinger_lower: Optional[np.ndarray] = None,
    title: str = "Technical Indicators",
    height: int = 600
) -> go.Figure:
    """
    Plot rolling metrics and technical indicators.

    Args:
        dates: DateTime index
        prices: Price series
        sma_20: 20-day simple moving average
        sma_50: 50-day simple moving average
        bollinger_upper: Upper Bollinger band
        bollinger_lower: Lower Bollinger band
        title: Chart title
        height: Chart height

    Returns:
        Plotly figure
    """
    fig = go.Figure()

    # Price
    fig.add_trace(go.Scatter(
        x=dates,
        y=prices,
        mode='lines',
        name='Price',
        line=dict(color='blue', width=2)
    ))

    # SMA 20
    if sma_20 is not None:
        fig.add_trace(go.Scatter(
            x=dates,
            y=sma_20,
            mode='lines',
            name='SMA 20',
            line=dict(color='orange', width=1.5, dash='dash')
        ))

    # SMA 50
    if sma_50 is not None:
        fig.add_trace(go.Scatter(
            x=dates,
            y=sma_50,
            mode='lines',
            name='SMA 50',
            line=dict(color='green', width=1.5, dash='dash')
        ))

    # Bollinger Bands
    if bollinger_upper is not None and bollinger_lower is not None:
        fig.add_trace(go.Scatter(
            x=dates,
            y=bollinger_upper,
            mode='lines',
            name='Upper BB',
            line=dict(width=0),
            showlegend=False
        ))

        fig.add_trace(go.Scatter(
            x=dates,
            y=bollinger_lower,
            mode='lines',
            name='Bollinger Bands',
            line=dict(width=0),
            fillcolor='rgba(128, 128, 128, 0.2)',
            fill='tonexty'
        ))

    fig.update_layout(
        title=title,
        xaxis_title='Date',
        yaxis_title='Price',
        height=height,
        hovermode='x unified',
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )

    return fig


def save_figure(fig: go.Figure, filename: str, format: str = 'html'):
    """
    Save plotly figure to file.

    Args:
        fig: Plotly figure
        filename: Output filename
        format: Output format ('html', 'png', 'svg', 'pdf')
    """
    if format == 'html':
        fig.write_html(filename)
    else:
        fig.write_image(filename)
