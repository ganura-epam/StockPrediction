# Stock Price Prediction with LSTM

A production-grade stock price prediction system using LSTM neural networks for next-day price forecasting with comprehensive risk assessment and interactive visualizations.

## Features

- **Next-day Price Predictions**: Forecast stock prices 1 day ahead with 95% confidence intervals
- **Technical Analysis**: 15+ technical indicators (SMA, EMA, RSI, MACD, Bollinger Bands, ATR, OBV)
- **Risk Assessment**: Value at Risk (VaR), Sharpe ratio, volatility analysis, max drawdown
- **Backtesting**: Walk-forward validation with realistic trading simulation
- **Interactive Dashboard**: Real-time predictions with Streamlit web interface
- **Multi-Stock Support**: Works with any stock ticker via yfinance API
- **Comprehensive Evaluation**: RMSE, MAE, MAPE, directional accuracy metrics

## Project Structure

```
StockPrediction/
├── config/                 # Configuration files
├── data/                   # Data storage (raw, processed, predictions)
├── src/                    # Source code
│   ├── data/              # Data fetching and preprocessing
│   ├── models/            # LSTM model and training
│   ├── evaluation/        # Metrics and backtesting
│   └── utils/             # Utilities (logging, visualization)
├── notebooks/             # Jupyter notebooks for analysis
├── dashboard/             # Streamlit web dashboard
├── models/saved_models/   # Trained model checkpoints
├── scripts/               # CLI scripts
└── tests/                 # Unit tests
```

## Installation

### Prerequisites

- Python 3.8+
- pip or conda

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd StockPrediction
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Quick Start

### Train a Model

```bash
python scripts/train_model.py --ticker AAPL --start-date 2020-01-01 --epochs 100
```

### Make Predictions

```bash
python scripts/predict.py --ticker AAPL --model models/saved_models/AAPL_model.h5
```

### Run Backtesting

```bash
python scripts/backtest.py --ticker AAPL --start-date 2023-01-01
```

### Launch Dashboard

```bash
streamlit run dashboard/app.py
```

Then navigate to `http://localhost:8501` in your browser.

## Usage

### Python API

```python
from src.data.data_fetcher import StockDataFetcher
from src.data.feature_engineer import FeatureEngineer
from src.models.lstm_model import LSTMModel
from src.models.trainer import ModelTrainer
from src.models.predictor import StockPredictor

# Fetch data
fetcher = StockDataFetcher()
data = fetcher.fetch('AAPL', start_date='2020-01-01')

# Engineer features
engineer = FeatureEngineer()
features = engineer.create_features(data)

# Train model
model = LSTMModel(input_shape=(60, features.shape[1]))
trainer = ModelTrainer(model)
trainer.train(features, epochs=100)

# Make predictions
predictor = StockPredictor(model)
prediction = predictor.predict_next_day(data)
print(f"Predicted price: ${prediction['price']:.2f}")
print(f"Confidence interval: ${prediction['lower']:.2f} - ${prediction['upper']:.2f}")
```

### Jupyter Notebooks

Explore the interactive notebooks in the `notebooks/` directory:

1. **01_data_exploration.ipynb**: EDA and data quality analysis
2. **02_feature_engineering.ipynb**: Technical indicators and feature analysis
3. **03_model_training.ipynb**: Model training experiments and tuning
4. **04_backtesting.ipynb**: Historical performance validation

## Configuration

### Model Configuration (`config/config.yaml`)

```yaml
data:
  sequence_length: 60  # Days of historical data
  train_split: 0.7
  val_split: 0.15
  test_split: 0.15

model:
  lstm_units: [128, 64, 32]
  dropout_rate: 0.2
  learning_rate: 0.001
  batch_size: 32
  epochs: 100
```

### Trading Configuration (`config/trading_config.yaml`)

```yaml
trading:
  confidence_threshold: 0.6  # Minimum confidence to trade
  price_change_threshold: 0.02  # 2% minimum price movement
  risk_limit: 0.03  # 3% maximum risk per trade
  transaction_cost: 0.001  # 0.1% per trade
```

## Model Architecture

```
Input (60, features) → LSTM(128) → Dropout(0.2) →
LSTM(64) → Dropout(0.2) → LSTM(32) → Dense(16) → Output(1)
```

- **Sequence Length**: 60 days
- **Features**: OHLCV + 15+ technical indicators
- **Output**: Next-day closing price
- **Loss**: Mean Squared Error (MSE)
- **Optimizer**: Adam with adaptive learning rate

## Performance Metrics

### Regression Metrics
- **RMSE**: Root Mean Squared Error
- **MAE**: Mean Absolute Error
- **MAPE**: Mean Absolute Percentage Error
- **R²**: Coefficient of determination

### Trading Metrics
- **Directional Accuracy**: % of correct up/down predictions
- **Sharpe Ratio**: Risk-adjusted returns
- **Max Drawdown**: Largest peak-to-trough decline
- **Win Rate**: % of profitable trades

## Risk Management

This system includes comprehensive risk assessment:

- **Confidence Intervals**: 95% prediction intervals using Monte Carlo Dropout
- **Volatility Analysis**: Historical and implied volatility
- **Value at Risk (VaR)**: Potential loss estimation
- **Stress Testing**: Performance under extreme scenarios
- **Position Sizing**: Risk-adjusted position recommendations

## Testing

Run unit tests:
```bash
pytest tests/ -v
```

Run specific test:
```bash
pytest tests/test_data_fetcher.py -v
```

## Production Deployment

### Model Monitoring
- Track prediction accuracy daily
- Retrain when accuracy drops below threshold
- Monitor market regime changes

### Risk Controls
- Never risk more than configured limit
- Use stop-loss orders
- Diversify across multiple stocks
- Consider market volatility (VIX)

### Data Quality
- Validate data for gaps and anomalies
- Handle market holidays
- Account for corporate actions (splits, dividends)

## Limitations and Disclaimers

⚠️ **IMPORTANT DISCLAIMER** ⚠️

This software is for **educational and research purposes only**.

- Past performance does not guarantee future results
- Stock market predictions are inherently uncertain
- Always consult with a financial advisor before making investment decisions
- The creators assume no liability for financial losses
- Use at your own risk

## Technical Requirements

- **Memory**: 8GB+ RAM recommended
- **Storage**: 5GB+ for historical data and models
- **GPU**: Optional but recommended for faster training (CUDA-compatible)
- **Internet**: Required for fetching stock data via yfinance

## Troubleshooting

### Common Issues

**1. yfinance download fails**
```python
# Solution: Update yfinance
pip install --upgrade yfinance
```

**2. TensorFlow GPU not detected**
```python
# Solution: Install tensorflow-gpu and CUDA toolkit
pip install tensorflow-gpu
```

**3. Streamlit dashboard slow**
```python
# Solution: Cache model and data loading
# Already implemented with @st.cache_resource and @st.cache_data
```

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

MIT License - see LICENSE file for details

## Citation

If you use this code in your research, please cite:

```bibtex
@software{stock_prediction_lstm,
  title = {Stock Price Prediction with LSTM},
  author = {Your Name},
  year = {2024},
  url = {https://github.com/yourusername/StockPrediction}
}
```

## Contact

For questions, issues, or suggestions:
- Open an issue on GitHub
- Email: your.email@example.com

## Acknowledgments

- yfinance for stock data API
- TensorFlow/Keras for deep learning framework
- Streamlit for interactive dashboards
- pandas-ta for technical indicators

---

**Built with ❤️ for data science and quantitative finance**
