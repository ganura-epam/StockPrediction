#!/usr/bin/env python3
"""
CLI script for making stock price predictions with trained models.

Usage:
    python predict.py --ticker AAPL --model-path ./outputs/AAPL/model.pth
"""

import argparse
import sys
import os
from pathlib import Path
from datetime import datetime, timedelta
import json
import torch

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from data.data_fetcher import StockDataFetcher
from features.technical_indicators import TechnicalIndicators
from features.sentiment_analyzer import SentimentAnalyzer
from models.lstm_model import LSTMModel
from models.transformer_model import TransformerModel
from models.ensemble_model import EnsembleModel
from utils.visualization import (
    plot_prediction_with_confidence,
    plot_candlestick,
    plot_rolling_metrics,
    save_figure
)

import numpy as np
import pandas as pd


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Make stock price predictions',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Required arguments
    parser.add_argument(
        '--ticker',
        type=str,
        required=True,
        help='Stock ticker symbol (e.g., AAPL, GOOGL)'
    )
    parser.add_argument(
        '--model-path',
        type=str,
        required=True,
        help='Path to trained model file'
    )

    # Optional arguments
    parser.add_argument(
        '--config-path',
        type=str,
        help='Path to config JSON file (auto-detected if not provided)'
    )
    parser.add_argument(
        '--days-ahead',
        type=int,
        default=5,
        help='Number of days to predict ahead'
    )
    parser.add_argument(
        '--start',
        type=str,
        default=(datetime.now() - timedelta(days=90)).strftime('%Y-%m-%d'),
        help='Start date for historical data (YYYY-MM-DD)'
    )
    parser.add_argument(
        '--end',
        type=str,
        default=datetime.now().strftime('%Y-%m-%d'),
        help='End date for historical data (YYYY-MM-DD)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='./predictions',
        help='Output directory for predictions'
    )
    parser.add_argument(
        '--save-plots',
        action='store_true',
        default=True,
        help='Save visualization plots'
    )
    parser.add_argument(
        '--confidence-interval',
        type=float,
        default=0.95,
        help='Confidence interval for predictions (0-1)'
    )

    return parser.parse_args()


def load_config(config_path: str = None, model_path: str = None) -> dict:
    """
    Load configuration file.

    Args:
        config_path: Path to config file
        model_path: Path to model file (used to auto-detect config)

    Returns:
        Configuration dictionary
    """
    if config_path and Path(config_path).exists():
        with open(config_path, 'r') as f:
            return json.load(f)

    # Try to auto-detect config file
    if model_path:
        model_dir = Path(model_path).parent
        auto_config = model_dir / 'config.json'
        if auto_config.exists():
            print(f"Auto-detected config file: {auto_config}")
            with open(auto_config, 'r') as f:
                return json.load(f)

    print("Warning: No config file found. Using default configuration.")
    return {
        'sequence_length': 60,
        'features': ['Open', 'High', 'Low', 'Close', 'Volume']
    }


def calculate_confidence_bands(
    predictions: np.ndarray,
    residuals: np.ndarray,
    confidence: float = 0.95
) -> tuple:
    """
    Calculate confidence bands for predictions.

    Args:
        predictions: Array of predictions
        residuals: Historical prediction errors
        confidence: Confidence level

    Returns:
        Tuple of (lower_bound, upper_bound)
    """
    # Calculate standard error
    std_error = np.std(residuals)

    # Z-score for confidence level
    from scipy import stats
    z_score = stats.norm.ppf((1 + confidence) / 2)

    # Calculate bands
    margin = z_score * std_error
    lower_bound = predictions - margin
    upper_bound = predictions + margin

    return lower_bound, upper_bound


def main():
    """Main prediction function."""
    args = parse_arguments()

    print("=" * 60)
    print("Stock Price Prediction")
    print("=" * 60)
    print(f"\nTicker: {args.ticker}")
    print(f"Model: {args.model_path}")
    print(f"Prediction horizon: {args.days_ahead} days")
    print()

    # Create output directory
    output_dir = Path(args.output_dir) / args.ticker / datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}\n")

    # 1. Load configuration
    print("Step 1: Loading configuration...")
    config = load_config(args.config_path, args.model_path)
    sequence_length = config.get('sequence_length', 60)
    features_list = config.get('features', ['Open', 'High', 'Low', 'Close', 'Volume'])
    model_type = config.get('model', 'lstm')
    print(f"  Model type: {model_type}")
    print(f"  Sequence length: {sequence_length}")
    print(f"  Features: {len(features_list)}\n")

    # 2. Fetch recent data
    print("Step 2: Fetching recent stock data...")
    fetcher = StockDataFetcher()
    df = fetcher.fetch_stock_data(args.ticker, args.start, args.end)
    print(f"Fetched {len(df)} rows of data")
    print(f"Date range: {df.index[0]} to {df.index[-1]}\n")

    # 3. Feature engineering
    print("Step 3: Feature engineering...")
    tech_indicators = TechnicalIndicators()
    df = tech_indicators.add_all_indicators(df)

    # Remove NaN values
    df = df.dropna()
    print(f"After feature engineering: {len(df)} rows\n")

    # Extract features
    try:
        feature_data = df[features_list].values
    except KeyError as e:
        print(f"Error: Missing features in data. {e}")
        print(f"Available columns: {df.columns.tolist()}")
        sys.exit(1)

    # 4. Load model
    print("Step 4: Loading trained model...")

    try:
        if model_type == 'lstm':
            model = LSTMModel(
                input_dim=len(features_list),
                hidden_dim=128,
                num_layers=2,
                output_dim=1,
                dropout=0.2
            )
        elif model_type == 'transformer':
            model = TransformerModel(
                input_dim=len(features_list),
                d_model=128,
                nhead=8,
                num_layers=4,
                output_dim=1,
                dropout=0.1
            )
        elif model_type == 'ensemble':
            model = EnsembleModel(
                input_dim=len(features_list),
                output_dim=1
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        model.load(args.model_path)
        print("Model loaded successfully!\n")

    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)

    # 5. Make predictions
    print("Step 5: Making predictions...")

    # Get recent sequence for prediction
    if len(feature_data) < sequence_length:
        print(f"Error: Not enough data. Need at least {sequence_length} days.")
        sys.exit(1)

    # Make iterative predictions for multiple days
    predictions_list = []
    current_data = feature_data.copy()

    for day in range(args.days_ahead):
        # Predict next day
        pred = model.predict(current_data, sequence_length=sequence_length)
        next_price = pred[-1, 0]
        predictions_list.append(next_price)

        # For simplicity, use the predicted price for all features
        # In practice, you'd want to update other features accordingly
        next_features = current_data[-1].copy()
        next_features[features_list.index('Close')] = next_price

        # Add to data for next iteration
        current_data = np.vstack([current_data, next_features])

    predictions = np.array(predictions_list)

    # Calculate confidence bands
    print("Step 6: Calculating confidence intervals...")
    historical_predictions = model.predict(feature_data, sequence_length=sequence_length)
    actual_prices = df['Close'].values[sequence_length:]
    residuals = actual_prices[:len(historical_predictions)] - historical_predictions.flatten()

    lower_bound, upper_bound = calculate_confidence_bands(
        predictions,
        residuals,
        args.confidence_interval
    )

    # Generate future dates
    last_date = df.index[-1]
    future_dates = pd.date_range(
        start=last_date + timedelta(days=1),
        periods=args.days_ahead,
        freq='B'  # Business days
    )

    # 7. Display results
    print("\n" + "=" * 60)
    print("PREDICTION RESULTS")
    print("=" * 60)
    print(f"\nCurrent Price (as of {last_date.strftime('%Y-%m-%d')}): ${df['Close'].iloc[-1]:.2f}")
    print(f"\nPredictions for next {args.days_ahead} days:")
    print("-" * 60)

    for i, (date, pred, lower, upper) in enumerate(zip(future_dates, predictions, lower_bound, upper_bound), 1):
        change_pct = (pred - df['Close'].iloc[-1]) / df['Close'].iloc[-1] * 100
        print(f"Day {i} ({date.strftime('%Y-%m-%d')}): ${pred:.2f} [{lower:.2f} - ${upper:.2f}] ({change_pct:+.2f}%)")

    print("\n" + "=" * 60)

    # 8. Save results
    print("\nStep 7: Saving results...")

    # Save predictions to CSV
    predictions_df = pd.DataFrame({
        'Date': future_dates,
        'Predicted_Price': predictions,
        'Lower_Bound': lower_bound,
        'Upper_Bound': upper_bound,
        'Change_Percent': [(p - df['Close'].iloc[-1]) / df['Close'].iloc[-1] * 100 for p in predictions]
    })
    predictions_df.to_csv(output_dir / 'predictions.csv', index=False)
    print(f"  Predictions saved to: {output_dir / 'predictions.csv'}")

    # Save summary
    summary = {
        'ticker': args.ticker,
        'prediction_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'current_price': float(df['Close'].iloc[-1]),
        'days_ahead': args.days_ahead,
        'predictions': predictions.tolist(),
        'confidence_interval': args.confidence_interval
    }

    with open(output_dir / 'summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    # 9. Generate visualizations
    if args.save_plots:
        print("\nStep 8: Generating visualizations...")

        # Combine historical and predicted data
        historical_dates = df.index[-90:]  # Last 90 days
        historical_prices = df['Close'].values[-90:]

        combined_dates = pd.DatetimeIndex(list(historical_dates) + list(future_dates))
        combined_actual = np.concatenate([historical_prices, [np.nan] * len(predictions)])
        combined_predicted = np.concatenate([[np.nan] * len(historical_prices), predictions])
        combined_lower = np.concatenate([[np.nan] * len(historical_prices), lower_bound])
        combined_upper = np.concatenate([[np.nan] * len(historical_prices), upper_bound])

        # Prediction plot
        fig1 = plot_prediction_with_confidence(
            combined_dates,
            combined_actual,
            combined_predicted,
            combined_lower,
            combined_upper,
            title=f"{args.ticker} Price Forecast ({args.days_ahead} days)"
        )
        save_figure(fig1, str(output_dir / 'forecast.html'))
        print(f"  Forecast plot saved")

        # Candlestick chart
        recent_df = df.iloc[-90:]
        fig2 = plot_candlestick(recent_df, title=f"{args.ticker} Recent Price Action")
        save_figure(fig2, str(output_dir / 'candlestick.html'))
        print(f"  Candlestick chart saved")

        # Technical indicators
        fig3 = plot_rolling_metrics(
            recent_df.index,
            recent_df['Close'].values,
            sma_20=recent_df.get('SMA_20'),
            sma_50=recent_df.get('SMA_50'),
            bollinger_upper=recent_df.get('BB_upper'),
            bollinger_lower=recent_df.get('BB_lower'),
            title=f"{args.ticker} Technical Indicators"
        )
        save_figure(fig3, str(output_dir / 'technical_indicators.html'))
        print(f"  Technical indicators plot saved")

    print("\n" + "=" * 60)
    print("Prediction completed successfully!")
    print(f"All results saved to: {output_dir}")
    print("=" * 60)


if __name__ == '__main__':
    main()
