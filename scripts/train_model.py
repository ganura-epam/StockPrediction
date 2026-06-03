#!/usr/bin/env python3
"""
CLI script for training stock prediction models.

Usage:
    python train_model.py --ticker AAPL --start 2020-01-01 --end 2024-01-01
"""

import argparse
import sys
import os
from pathlib import Path
from datetime import datetime, timedelta
import json

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from data.data_fetcher import StockDataFetcher
from features.technical_indicators import TechnicalIndicators
from features.sentiment_analyzer import SentimentAnalyzer
from models.lstm_model import LSTMModel
from models.transformer_model import TransformerModel
from models.ensemble_model import EnsembleModel
from evaluation.backtester import Backtester, BacktestConfig
from evaluation.risk_assessor import RiskAssessor
from utils.visualization import (
    plot_training_history,
    plot_prediction_with_confidence,
    plot_actual_vs_predicted_scatter,
    save_figure
)

import numpy as np
import pandas as pd


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Train stock prediction model',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Data arguments
    parser.add_argument(
        '--ticker',
        type=str,
        required=True,
        help='Stock ticker symbol (e.g., AAPL, GOOGL)'
    )
    parser.add_argument(
        '--start',
        type=str,
        default=(datetime.now() - timedelta(days=365*3)).strftime('%Y-%m-%d'),
        help='Start date (YYYY-MM-DD)'
    )
    parser.add_argument(
        '--end',
        type=str,
        default=datetime.now().strftime('%Y-%m-%d'),
        help='End date (YYYY-MM-DD)'
    )

    # Model arguments
    parser.add_argument(
        '--model',
        type=str,
        choices=['lstm', 'transformer', 'ensemble'],
        default='lstm',
        help='Model architecture'
    )
    parser.add_argument(
        '--sequence-length',
        type=int,
        default=60,
        help='Sequence length for time series'
    )
    parser.add_argument(
        '--prediction-horizon',
        type=int,
        default=1,
        help='Number of days to predict ahead'
    )

    # Training arguments
    parser.add_argument(
        '--epochs',
        type=int,
        default=100,
        help='Number of training epochs'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=32,
        help='Batch size'
    )
    parser.add_argument(
        '--learning-rate',
        type=float,
        default=0.001,
        help='Learning rate'
    )
    parser.add_argument(
        '--validation-split',
        type=float,
        default=0.2,
        help='Validation split ratio'
    )

    # Feature arguments
    parser.add_argument(
        '--use-technical',
        action='store_true',
        default=True,
        help='Use technical indicators'
    )
    parser.add_argument(
        '--use-sentiment',
        action='store_true',
        default=False,
        help='Use sentiment analysis'
    )

    # Output arguments
    parser.add_argument(
        '--output-dir',
        type=str,
        default='./outputs',
        help='Output directory for model and results'
    )
    parser.add_argument(
        '--save-model',
        action='store_true',
        default=True,
        help='Save trained model'
    )
    parser.add_argument(
        '--save-plots',
        action='store_true',
        default=True,
        help='Save visualization plots'
    )

    # Backtesting arguments
    parser.add_argument(
        '--run-backtest',
        action='store_true',
        default=True,
        help='Run backtesting'
    )
    parser.add_argument(
        '--initial-capital',
        type=float,
        default=100000,
        help='Initial capital for backtesting'
    )

    return parser.parse_args()


def main():
    """Main training function."""
    args = parse_arguments()

    print("=" * 60)
    print("Stock Prediction Model Training")
    print("=" * 60)
    print(f"\nTicker: {args.ticker}")
    print(f"Date Range: {args.start} to {args.end}")
    print(f"Model: {args.model}")
    print(f"Sequence Length: {args.sequence_length}")
    print(f"Prediction Horizon: {args.prediction_horizon}")
    print()

    # Create output directory
    output_dir = Path(args.output_dir) / args.ticker / datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}\n")

    # 1. Fetch data
    print("Step 1: Fetching stock data...")
    fetcher = StockDataFetcher()
    df = fetcher.fetch_stock_data(args.ticker, args.start, args.end)
    print(f"Fetched {len(df)} rows of data")
    print(f"Date range: {df.index[0]} to {df.index[-1]}\n")

    # 2. Feature engineering
    print("Step 2: Feature engineering...")
    features_list = []

    if args.use_technical:
        print("  - Adding technical indicators...")
        tech_indicators = TechnicalIndicators()
        df = tech_indicators.add_all_indicators(df)
        features_list.extend([
            'SMA_20', 'SMA_50', 'EMA_12', 'EMA_26',
            'RSI', 'MACD', 'MACD_signal',
            'BB_upper', 'BB_middle', 'BB_lower',
            'ATR', 'OBV'
        ])

    if args.use_sentiment:
        print("  - Adding sentiment analysis...")
        sentiment_analyzer = SentimentAnalyzer()
        try:
            sentiment_df = sentiment_analyzer.analyze_stock_sentiment(args.ticker)
            df = df.join(sentiment_df, how='left')
            df['sentiment_score'].fillna(0, inplace=True)
            features_list.append('sentiment_score')
        except Exception as e:
            print(f"  Warning: Could not fetch sentiment data: {e}")

    # Add price features
    features_list.extend(['Open', 'High', 'Low', 'Close', 'Volume'])

    # Remove NaN values
    df = df.dropna()
    print(f"After feature engineering: {len(df)} rows\n")

    # 3. Prepare data
    print("Step 3: Preparing training data...")
    feature_data = df[features_list].values
    target_data = df['Close'].values

    # 4. Create and train model
    print(f"Step 4: Training {args.model} model...")

    if args.model == 'lstm':
        model = LSTMModel(
            input_dim=len(features_list),
            hidden_dim=128,
            num_layers=2,
            output_dim=args.prediction_horizon,
            dropout=0.2
        )
    elif args.model == 'transformer':
        model = TransformerModel(
            input_dim=len(features_list),
            d_model=128,
            nhead=8,
            num_layers=4,
            output_dim=args.prediction_horizon,
            dropout=0.1
        )
    elif args.model == 'ensemble':
        model = EnsembleModel(
            input_dim=len(features_list),
            output_dim=args.prediction_horizon
        )
    else:
        raise ValueError(f"Unknown model type: {args.model}")

    # Train model
    history = model.train(
        feature_data,
        target_data,
        sequence_length=args.sequence_length,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_split=args.validation_split,
        learning_rate=args.learning_rate
    )
    print("Training completed!\n")

    # 5. Make predictions
    print("Step 5: Making predictions...")
    predictions = model.predict(feature_data, sequence_length=args.sequence_length)

    # Align predictions with actual values
    actual_aligned = target_data[args.sequence_length:]
    pred_aligned = predictions.flatten()[:len(actual_aligned)]
    dates_aligned = df.index[args.sequence_length:args.sequence_length + len(actual_aligned)]

    # Calculate metrics
    mse = np.mean((actual_aligned - pred_aligned) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(actual_aligned - pred_aligned))
    mape = np.mean(np.abs((actual_aligned - pred_aligned) / actual_aligned)) * 100

    print(f"Prediction Metrics:")
    print(f"  RMSE: ${rmse:.2f}")
    print(f"  MAE: ${mae:.2f}")
    print(f"  MAPE: {mape:.2f}%\n")

    # 6. Run backtesting
    if args.run_backtest:
        print("Step 6: Running backtest...")
        backtest_config = BacktestConfig(
            initial_capital=args.initial_capital,
            transaction_cost=0.001,
            position_size=0.95,
            risk_per_trade=0.02
        )

        backtester = Backtester(backtest_config)
        backtest_results = backtester.run_backtest(
            dates_aligned,
            actual_aligned,
            pred_aligned
        )

        # Print backtest report
        report = backtester.generate_report(backtest_results)
        print(report)

        # Save report
        with open(output_dir / 'backtest_report.txt', 'w') as f:
            f.write(report)

    # 7. Risk assessment
    print("Step 7: Risk assessment...")
    risk_assessor = RiskAssessor()
    risk_report = risk_assessor.generate_risk_report(actual_aligned)
    risk_report_str = risk_assessor.format_risk_report(risk_report)
    print(risk_report_str)

    # Save risk report
    with open(output_dir / 'risk_report.txt', 'w') as f:
        f.write(risk_report_str)

    # 8. Save results
    print("Step 8: Saving results...")

    # Save model
    if args.save_model:
        model_path = output_dir / f"{args.model}_model.pth"
        model.save(str(model_path))
        print(f"  Model saved to: {model_path}")

    # Save predictions
    results_df = pd.DataFrame({
        'Date': dates_aligned,
        'Actual': actual_aligned,
        'Predicted': pred_aligned
    })
    results_df.to_csv(output_dir / 'predictions.csv', index=False)
    print(f"  Predictions saved to: {output_dir / 'predictions.csv'}")

    # Save configuration
    config = {
        'ticker': args.ticker,
        'start_date': args.start,
        'end_date': args.end,
        'model': args.model,
        'sequence_length': args.sequence_length,
        'prediction_horizon': args.prediction_horizon,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.learning_rate,
        'features': features_list,
        'metrics': {
            'rmse': float(rmse),
            'mae': float(mae),
            'mape': float(mape)
        }
    }

    with open(output_dir / 'config.json', 'w') as f:
        json.dump(config, f, indent=2)

    # 9. Generate plots
    if args.save_plots:
        print("\nStep 9: Generating visualizations...")

        # Training history
        fig1 = plot_training_history(history, title=f"{args.ticker} Training History")
        save_figure(fig1, str(output_dir / 'training_history.html'))
        print(f"  Training history plot saved")

        # Predictions with confidence
        fig2 = plot_prediction_with_confidence(
            dates_aligned,
            actual_aligned,
            pred_aligned,
            title=f"{args.ticker} Price Predictions"
        )
        save_figure(fig2, str(output_dir / 'predictions.html'))
        print(f"  Predictions plot saved")

        # Scatter plot
        fig3 = plot_actual_vs_predicted_scatter(
            actual_aligned,
            pred_aligned,
            title=f"{args.ticker} Actual vs Predicted"
        )
        save_figure(fig3, str(output_dir / 'scatter.html'))
        print(f"  Scatter plot saved")

    print("\n" + "=" * 60)
    print("Training completed successfully!")
    print(f"All results saved to: {output_dir}")
    print("=" * 60)


if __name__ == '__main__':
    main()
