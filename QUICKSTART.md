# Quick Start Guide

Get up and running with the Stock Price Prediction system in minutes!

## Prerequisites

- Python 3.8 or higher
- pip or conda
- (Optional) GPU with CUDA for faster training

## Installation

### 1. Clone and Setup Virtual Environment

```bash
cd StockPrediction
python -m venv venv

# On macOS/Linux:
source venv/bin/activate

# On Windows:
venv\Scripts\activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

**Note:** This will install TensorFlow, which is ~500MB. If you only want to test the data pipeline first, you can skip TensorFlow and install it later.

### 3. Verify Installation

```bash
python -c "from src.data.data_fetcher import StockDataFetcher; print('✅ Installation successful!')"
```

## Quick Test - Data Pipeline

Test the data fetching and feature engineering (works without TensorFlow):

```python
from src.data.data_fetcher import StockDataFetcher
from src.data.feature_engineer import FeatureEngineer

# Fetch Apple stock data
fetcher = StockDataFetcher()
data = fetcher.fetch('AAPL', start_date='2023-01-01')
print(f"✅ Fetched {len(data)} days of data")

# Create features
engineer = FeatureEngineer()
features = engineer.create_features(data)
print(f"✅ Created {features.shape[1]} features")
```

## Run Tests

```bash
# Test data pipeline
pytest tests/test_data_pipeline.py -v

# Run all tests
pytest tests/ -v
```

## Usage Examples

### Example 1: Fetch Stock Data

```python
from src.data.data_fetcher import StockDataFetcher

fetcher = StockDataFetcher()

# Single stock
data = fetcher.fetch('AAPL', start_date='2020-01-01')
print(data.head())

# Multiple stocks
tickers = ['AAPL', 'GOOGL', 'MSFT']
data_dict = fetcher.fetch_multiple(tickers, start_date='2023-01-01')

# Get latest price
price = fetcher.get_latest_price('AAPL')
print(f"Current AAPL price: ${price:.2f}")
```

### Example 2: Create Technical Indicators

```python
from src.data.feature_engineer import FeatureEngineer

engineer = FeatureEngineer()
features = engineer.create_features(data)

# View feature importance
importance = engineer.get_feature_importance(features)
print(importance.head(10))
```

### Example 3: Prepare Data for LSTM

```python
from src.data.preprocessor import DataPreprocessor
import yaml

# Load config
with open('config/config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Prepare sequences
preprocessor = DataPreprocessor(config)
X_train, y_train, X_val, y_val, X_test, y_test = preprocessor.prepare_data(features)

print(f"Training set: {X_train.shape}")
print(f"Features per day: {X_train.shape[2]}")
```

## Jupyter Notebook

Open the quick start notebook:

```bash
jupyter notebook notebooks/00_quick_start.ipynb
```

This notebook walks through:
1. Fetching stock data
2. Creating technical indicators
3. Data preprocessing
4. Model training (once implemented)

## Next Steps

### Train Your First Model (Coming Soon)

Once the LSTM model files are complete:

```bash
python scripts/train_model.py --ticker AAPL --start-date 2020-01-01 --epochs 50
```

### Launch the Dashboard (Coming Soon)

```bash
streamlit run dashboard/app.py
```

Then open http://localhost:8501 in your browser.

### Make Predictions (Coming Soon)

```bash
python scripts/predict.py --ticker AAPL --model models/saved_models/AAPL_model.h5
```

## Configuration

All settings are in YAML files:

### config/config.yaml
- Model architecture (LSTM layers, units, dropout)
- Training parameters (epochs, batch size, learning rate)
- Feature engineering (which indicators to use)

### config/trading_config.yaml
- Trading strategy (buy/sell thresholds)
- Risk management (position sizing, stop loss)
- Backtesting parameters

## Troubleshooting

### Issue: yfinance not downloading data

**Solution:** Update yfinance
```bash
pip install --upgrade yfinance
```

### Issue: TensorFlow installation fails

**Solution:** Install CPU-only version first
```bash
pip install tensorflow-cpu
```

### Issue: pandas_ta not found

**Solution:** Install pandas-ta
```bash
pip install pandas-ta
```
The system will fallback to manual implementations if not available.

### Issue: Out of memory during training

**Solution:** Reduce batch size in config/config.yaml
```yaml
model:
  batch_size: 16  # Reduce from 32
```

## Project Structure

```
StockPrediction/
├── config/              # Configuration files
├── src/
│   ├── data/           # ✅ Data fetching, preprocessing, features
│   ├── models/         # ⏳ LSTM model (in progress)
│   ├── evaluation/     # ⏳ Metrics, backtesting (in progress)
│   └── utils/          # ✅ Logging, visualization
├── notebooks/          # Jupyter notebooks
├── dashboard/          # ✅ Streamlit app (basic structure)
├── scripts/            # ⏳ CLI scripts (in progress)
├── tests/              # ✅ Unit tests
└── models/saved_models/ # Trained models (created after training)
```

Legend: ✅ Complete | ⏳ In Progress | ❌ Not Started

## Getting Help

- **Documentation**: See README.md and projectplan.md
- **Implementation Status**: Check IMPLEMENTATION_STATUS.md
- **Tests**: Run pytest to verify components
- **Issues**: Check GitHub issues or create a new one

## Example: Full Workflow

```python
import yaml
from src.data.data_fetcher import StockDataFetcher
from src.data.feature_engineer import FeatureEngineer
from src.data.preprocessor import DataPreprocessor

# 1. Fetch data
print("Step 1: Fetching data...")
fetcher = StockDataFetcher()
data = fetcher.fetch('AAPL', start_date='2020-01-01')

# 2. Create features
print("Step 2: Creating features...")
engineer = FeatureEngineer()
features = engineer.create_features(data)

# 3. Prepare data
print("Step 3: Preprocessing...")
with open('config/config.yaml', 'r') as f:
    config = yaml.safe_load(f)

preprocessor = DataPreprocessor(config)
X_train, y_train, X_val, y_val, X_test, y_test = preprocessor.prepare_data(features)

print(f"✅ Data pipeline complete!")
print(f"   Ready for LSTM training: {X_train.shape}")

# 4. Train model (once implemented)
# from src.models.lstm_model import LSTMModel
# from src.models.trainer import ModelTrainer
# model = LSTMModel(config)
# trainer = ModelTrainer(model, config)
# history = trainer.train(X_train, y_train, X_val, y_val)

# 5. Make predictions (once implemented)
# from src.models.predictor import StockPredictor
# predictor = StockPredictor(model, preprocessor, config)
# prediction = predictor.predict_next_day(data.tail(60))
# print(f"Predicted price: ${prediction['predicted_price']:.2f}")
```

## Performance Tips

1. **Use caching**: Data fetcher caches downloads automatically
2. **GPU acceleration**: Install tensorflow-gpu for 10-20x faster training
3. **Reduce sequence length**: Try 30 days instead of 60 for faster training
4. **Feature selection**: Use fewer features to speed up training
5. **Early stopping**: Enabled by default in trainer

## What's Working Now

✅ **Data Pipeline (Fully Functional)**
- Fetch any stock from yfinance
- Create 35-40 technical indicators
- Normalize and create sequences
- Chronological train/val/test splits

✅ **Testing**
- Unit tests for data pipeline
- Integration tests

✅ **Dashboard Structure**
- Basic Streamlit app
- Navigation and UI

⏳ **In Progress** (Being created by background agents)
- LSTM model architecture
- Training pipeline
- Prediction with confidence intervals
- Evaluation metrics
- Backtesting engine

## FAQs

**Q: Can I use this for trading?**
A: This is for educational purposes only. Always consult a financial advisor before making investment decisions.

**Q: How accurate are the predictions?**
A: Target is >55% directional accuracy. Actual performance depends on market conditions, training data, and hyperparameters.

**Q: Which stocks work best?**
A: Large-cap, liquid stocks (AAPL, GOOGL, MSFT) work better than small-cap or volatile stocks.

**Q: How often should I retrain?**
A: Recommended monthly for production use, or when prediction accuracy drops >10%.

**Q: Can I predict multiple days ahead?**
A: Currently only next-day predictions. Multi-step forecasting is a planned enhancement.

---

**Ready to predict stock prices? Start with the data pipeline test above!** 📈
