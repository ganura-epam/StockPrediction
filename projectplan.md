# Stock Price Prediction with LSTM - Detailed Project Plan

## Executive Summary

This document outlines the complete implementation plan for a production-grade stock price prediction system using LSTM (Long Short-Term Memory) neural networks. The system will provide next-day price forecasts with confidence intervals, comprehensive risk assessment, and interactive visualizations for trading decision support.

**Project Duration**: 10 days (phased approach)
**Technology Stack**: Python, TensorFlow/Keras, Streamlit, yfinance, pandas-ta
**Target Users**: Quantitative traders, portfolio managers, financial analysts
**Deployment**: Local development with production deployment readiness

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Architecture Design](#architecture-design)
3. [Detailed Implementation Plan](#detailed-implementation-plan)
4. [Technical Specifications](#technical-specifications)
5. [Risk Assessment](#risk-assessment)
6. [Testing Strategy](#testing-strategy)
7. [Deployment Plan](#deployment-plan)
8. [Maintenance & Monitoring](#maintenance--monitoring)

---

## Project Overview

### Objectives

1. **Primary Goal**: Build a robust LSTM-based system for next-day stock price prediction
2. **Accuracy Target**: Achieve >55% directional accuracy and Sharpe ratio >1.0
3. **Production Ready**: Include comprehensive error handling, logging, and monitoring
4. **User-Friendly**: Provide both programmatic API and interactive dashboard
5. **Extensible**: Design modular architecture for easy enhancement

### Key Features

#### Core Functionality
- Next-day price predictions with 95% confidence intervals
- Support for any stock ticker via yfinance API
- 15+ technical indicators for feature engineering
- Multiple evaluation metrics (RMSE, MAE, MAPE, R², directional accuracy)
- Walk-forward backtesting with realistic transaction costs

#### Risk Management
- Value at Risk (VaR) calculation
- Sharpe ratio and risk-adjusted returns
- Maximum drawdown analysis
- Volatility estimation (historical and GARCH)
- Stress testing scenarios

#### User Interfaces
- **CLI Scripts**: Command-line tools for training, prediction, and backtesting
- **Jupyter Notebooks**: Interactive analysis and experimentation
- **Web Dashboard**: Real-time Streamlit application with Plotly visualizations

### Success Criteria

| Metric | Target | Measurement Method |
|--------|--------|-------------------|
| Directional Accuracy | >55% | Backtesting on out-of-sample data |
| Sharpe Ratio | >1.0 | Annual risk-adjusted returns |
| RMSE | <10% of avg price | Rolling validation window |
| Max Drawdown | <20% | Historical simulation |
| Prediction Time | <5 seconds | Real-time dashboard performance |
| Test Coverage | >80% | pytest coverage report |

---

## Architecture Design

### System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        User Interfaces                       │
│  ┌─────────────┐  ┌─────────────┐  ┌───────────────────┐  │
│  │ CLI Scripts │  │  Notebooks  │  │ Streamlit Dashboard│  │
│  └──────┬──────┘  └──────┬──────┘  └────────┬──────────┘  │
└─────────┼─────────────────┼──────────────────┼─────────────┘
          │                 │                  │
          └─────────────────┼──────────────────┘
                            │
┌───────────────────────────┼─────────────────────────────────┐
│                     Core Application Layer                    │
│  ┌──────────────────────────────────────────────────────┐   │
│  │              Model Layer                              │   │
│  │  ┌──────────┐  ┌──────────┐  ┌──────────────────┐  │   │
│  │  │ LSTM     │  │ Trainer  │  │  Predictor       │  │   │
│  │  │ Model    │→ │ Pipeline │→ │  (w/ confidence) │  │   │
│  │  └──────────┘  └──────────┘  └──────────────────┘  │   │
│  └──────────────────────────────────────────────────────┘   │
│  ┌──────────────────────────────────────────────────────┐   │
│  │            Data Processing Layer                      │   │
│  │  ┌──────────┐  ┌──────────┐  ┌──────────────────┐  │   │
│  │  │  Data    │  │ Feature  │  │  Preprocessor    │  │   │
│  │  │ Fetcher  │→ │ Engineer │→ │  (normalization) │  │   │
│  │  └──────────┘  └──────────┘  └──────────────────┘  │   │
│  └──────────────────────────────────────────────────────┘   │
│  ┌──────────────────────────────────────────────────────┐   │
│  │            Evaluation Layer                           │   │
│  │  ┌──────────┐  ┌──────────┐  ┌──────────────────┐  │   │
│  │  │ Metrics  │  │Backtester│  │  Risk Assessor   │  │   │
│  │  │Calculator│  │ Engine   │  │  (VaR, Sharpe)   │  │   │
│  │  └──────────┘  └──────────┘  └──────────────────┘  │   │
│  └──────────────────────────────────────────────────────┘   │
└───────────────────────────┬─────────────────────────────────┘
                            │
┌───────────────────────────┼─────────────────────────────────┐
│                    Data Storage Layer                        │
│  ┌─────────────┐  ┌─────────────┐  ┌────────────────────┐ │
│  │  Raw Data   │  │  Processed  │  │  Trained Models    │ │
│  │   (CSV)     │  │   Features  │  │    (HDF5/Keras)    │ │
│  └─────────────┘  └─────────────┘  └────────────────────┘ │
└───────────────────────────┬─────────────────────────────────┘
                            │
┌───────────────────────────┼─────────────────────────────────┐
│                    External Services                         │
│  ┌─────────────────────┐        ┌────────────────────────┐ │
│  │  yfinance API       │        │  Configuration         │ │
│  │  (Stock Data)       │        │  (YAML files)          │ │
│  └─────────────────────┘        └────────────────────────┘ │
└─────────────────────────────────────────────────────────────┘
```

### Data Flow

```
Stock Ticker Input
      ↓
1. Data Fetcher (yfinance API)
      ↓
   Raw OHLCV Data
      ↓
2. Feature Engineer (Technical Indicators)
      ↓
   Feature Matrix
      ↓
3. Preprocessor (Normalization, Windowing)
      ↓
   Training/Test Sequences
      ↓
4. LSTM Model (Training/Inference)
      ↓
   Predictions
      ↓
5. Post-Processing (Denormalization, Confidence Intervals)
      ↓
   Final Predictions with Confidence
      ↓
6. Evaluation & Risk Assessment
      ↓
   Performance Metrics & Signals
      ↓
7. Visualization & Reporting
      ↓
   Dashboard / CLI Output
```

### Module Dependencies

```
src/
├── data/
│   ├── data_fetcher.py (depends on: yfinance)
│   ├── feature_engineer.py (depends on: pandas-ta, data_fetcher)
│   └── preprocessor.py (depends on: sklearn, feature_engineer)
│
├── models/
│   ├── lstm_model.py (depends on: tensorflow/keras)
│   ├── trainer.py (depends on: lstm_model, preprocessor)
│   └── predictor.py (depends on: lstm_model, preprocessor)
│
├── evaluation/
│   ├── metrics.py (depends on: sklearn, numpy)
│   ├── backtester.py (depends on: predictor, metrics)
│   └── risk_assessor.py (depends on: scipy, statsmodels)
│
└── utils/
    ├── logger.py (depends on: logging, colorlog)
    └── visualization.py (depends on: plotly, matplotlib)
```

---

## Detailed Implementation Plan

### Phase 1: Project Setup & Data Pipeline (Day 1)

#### 1.1 Project Structure Creation
**Files**: Directory structure, README.md, requirements.txt, .gitignore
**Time**: 1 hour
**Output**: Complete project skeleton

**Tasks**:
- Create all directories as per structure
- Write comprehensive README with usage examples
- List all dependencies in requirements.txt
- Configure .gitignore for Python, Jupyter, data files

#### 1.2 Configuration Management
**Files**: config/config.yaml, config/trading_config.yaml
**Time**: 1 hour
**Output**: Centralized configuration system

**Tasks**:
- Define model hyperparameters
- Set data processing parameters
- Configure training callbacks
- Define trading thresholds and risk limits

#### 1.3 Data Fetcher Implementation
**File**: src/data/data_fetcher.py
**Time**: 3 hours
**Output**: Robust stock data acquisition module

**Key Components**:
```python
class StockDataFetcher:
    def fetch(ticker, start_date, end_date):
        """Download stock data from yfinance"""
        # - Handle API rate limits
        # - Retry on failures with exponential backoff
        # - Validate data quality (no gaps, correct dates)
        # - Cache data locally
        # - Return pandas DataFrame with OHLCV

    def fetch_multiple(tickers, start_date, end_date):
        """Batch download for multiple stocks"""

    def get_latest_price(ticker):
        """Get most recent price for real-time prediction"""
```

**Error Handling**:
- Invalid ticker symbols
- Network timeouts
- Data quality issues (missing values, outliers)
- API rate limiting

**Testing**:
```python
# Test with known tickers
assert fetcher.fetch('AAPL', '2020-01-01').shape[0] > 0
# Test error handling
with pytest.raises(ValueError):
    fetcher.fetch('INVALID_TICKER')
```

#### 1.4 Data Preprocessor Implementation
**File**: src/data/preprocessor.py
**Time**: 3 hours
**Output**: Data cleaning and normalization module

**Key Components**:
```python
class DataPreprocessor:
    def clean_data(df):
        """Handle missing values, outliers"""
        # - Forward fill gaps (up to 5 days)
        # - Remove extreme outliers (>5 std dev)
        # - Ensure chronological order

    def normalize(df, method='minmax'):
        """Scale features to [0, 1]"""
        # - Fit scaler on training data only
        # - Transform train/val/test
        # - Save scaler for inverse transform

    def create_sequences(df, sequence_length=60):
        """Generate LSTM input sequences"""
        # - Sliding window approach
        # - X: last N days, y: next day price
        # - Ensure no data leakage

    def train_test_split(df, train=0.7, val=0.15, test=0.15):
        """Chronological split"""
        # - No shuffling (time series)
        # - Return indices for reproducibility
```

**Critical Considerations**:
- **No data leakage**: Scaler fitted only on training data
- **Chronological splits**: No random shuffling
- **Stationarity**: Consider differencing or log returns
- **Lookback period**: Default 60 days (tunable)

---

### Phase 2: Feature Engineering (Day 2)

#### 2.1 Technical Indicators Implementation
**File**: src/data/feature_engineer.py
**Time**: 4 hours
**Output**: Comprehensive technical analysis features

**Indicator Categories**:

1. **Trend Indicators**
   - SMA (Simple Moving Average): 10, 20, 50, 200 days
   - EMA (Exponential Moving Average): 12, 26 days
   - MACD (Moving Average Convergence Divergence)

2. **Momentum Indicators**
   - RSI (Relative Strength Index): 14 days
   - Stochastic Oscillator: %K, %D
   - Rate of Change (ROC)

3. **Volatility Indicators**
   - Bollinger Bands: Upper, Middle, Lower
   - ATR (Average True Range): 14 days
   - Standard Deviation: 20 days

4. **Volume Indicators**
   - OBV (On-Balance Volume)
   - Volume SMA
   - Volume Rate of Change

**Implementation**:
```python
class FeatureEngineer:
    def __init__(self, config):
        self.indicators = config['features']['technical_indicators']

    def create_features(self, df):
        """Generate all technical indicators"""
        df = self._add_trend_indicators(df)
        df = self._add_momentum_indicators(df)
        df = self._add_volatility_indicators(df)
        df = self._add_volume_indicators(df)
        df = self._add_price_features(df)
        df = self._add_temporal_features(df)
        return df.dropna()  # Remove initial NaN rows

    def _add_trend_indicators(self, df):
        """SMA, EMA, MACD"""
        import pandas_ta as ta
        df['SMA_10'] = ta.sma(df['Close'], length=10)
        df['SMA_20'] = ta.sma(df['Close'], length=20)
        df['EMA_12'] = ta.ema(df['Close'], length=12)
        macd = ta.macd(df['Close'])
        df = pd.concat([df, macd], axis=1)
        return df

    def _add_momentum_indicators(self, df):
        """RSI, Stochastic"""
        import pandas_ta as ta
        df['RSI_14'] = ta.rsi(df['Close'], length=14)
        stoch = ta.stoch(df['High'], df['Low'], df['Close'])
        df = pd.concat([df, stoch], axis=1)
        return df

    # Similar for other indicator types...
```

**Feature Correlation Analysis**:
- Remove highly correlated features (correlation > 0.95)
- Use feature importance from simple tree model
- Document which features are most predictive

#### 2.2 Price-Based Features
**Time**: 2 hours

**Features**:
```python
def _add_price_features(df):
    """Calculate price-derived features"""
    # Returns
    df['returns'] = df['Close'].pct_change()
    df['log_returns'] = np.log(df['Close'] / df['Close'].shift(1))

    # Price differences
    df['price_change'] = df['Close'] - df['Close'].shift(1)
    df['high_low_range'] = df['High'] - df['Low']
    df['open_close_range'] = df['Close'] - df['Open']

    # Lag features
    for lag in [1, 2, 3, 5, 10]:
        df[f'close_lag_{lag}'] = df['Close'].shift(lag)

    return df
```

#### 2.3 Temporal Features
**Time**: 1 hour

**Features**:
```python
def _add_temporal_features(df):
    """Time-based features with cyclical encoding"""
    # Day of week (Monday=0, Friday=4)
    df['day_of_week'] = df.index.dayofweek
    df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 5)
    df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 5)

    # Month (1-12)
    df['month'] = df.index.month
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

    # Quarter
    df['quarter'] = df.index.quarter

    # Special dates
    df['is_month_start'] = df.index.is_month_start.astype(int)
    df['is_month_end'] = df.index.is_month_end.astype(int)
    df['is_quarter_end'] = df.index.is_quarter_end.astype(int)

    return df
```

**Rationale for Cyclical Encoding**:
- Day 0 (Monday) and Day 4 (Friday) should be "close" in feature space
- Sine/cosine transformation preserves cyclical relationships
- Better than one-hot encoding for time series

---

### Phase 3: LSTM Model Development (Days 3-4)

#### 3.1 Model Architecture
**File**: src/models/lstm_model.py
**Time**: 3 hours
**Output**: Configurable LSTM architecture

**Architecture Design**:
```python
class LSTMModel:
    def __init__(self, config):
        """
        Input: (batch_size, sequence_length, num_features)
        Output: (batch_size, 1) - next day price
        """
        self.config = config
        self.model = None

    def build_model(self, input_shape):
        """Construct LSTM architecture"""
        from tensorflow import keras
        from tensorflow.keras import layers

        model = keras.Sequential([
            # LSTM Layer 1
            layers.LSTM(
                128,
                return_sequences=True,
                input_shape=input_shape,
                name='lstm_1'
            ),
            layers.Dropout(0.2),

            # LSTM Layer 2
            layers.LSTM(
                64,
                return_sequences=True,
                name='lstm_2'
            ),
            layers.Dropout(0.2),

            # LSTM Layer 3
            layers.LSTM(
                32,
                return_sequences=False,
                name='lstm_3'
            ),
            layers.Dropout(0.2),

            # Dense layers
            layers.Dense(16, activation='relu', name='dense_1'),
            layers.Dropout(0.2),
            layers.Dense(1, activation='linear', name='output')
        ])

        self.model = model
        return model

    def compile_model(self, learning_rate=0.001):
        """Compile with optimizer and loss"""
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate),
            loss='mse',
            metrics=['mae', 'mape']
        )

    def summary(self):
        """Print model architecture"""
        return self.model.summary()
```

**Hyperparameter Justification**:
- **3 LSTM layers**: Capture short, medium, long-term patterns
- **Decreasing units (128→64→32)**: Hierarchical feature extraction
- **Dropout 0.2**: Prevent overfitting without losing too much information
- **Linear output**: Regression task (predicting price)
- **MSE loss**: Standard for regression, penalizes large errors

#### 3.2 Training Pipeline
**File**: src/models/trainer.py
**Time**: 4 hours
**Output**: Robust training with callbacks

**Key Components**:
```python
class ModelTrainer:
    def __init__(self, model, config):
        self.model = model
        self.config = config
        self.history = None

    def train(self, X_train, y_train, X_val, y_val):
        """Train model with callbacks"""
        callbacks = self._setup_callbacks()

        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=self.config['epochs'],
            batch_size=self.config['batch_size'],
            callbacks=callbacks,
            shuffle=False,  # Important for time series!
            verbose=1
        )

        return self.history

    def _setup_callbacks(self):
        """Configure training callbacks"""
        from tensorflow.keras.callbacks import (
            EarlyStopping, ModelCheckpoint,
            ReduceLROnPlateau, TensorBoard
        )

        callbacks = [
            # Early stopping
            EarlyStopping(
                monitor='val_loss',
                patience=10,
                min_delta=0.0001,
                restore_best_weights=True,
                verbose=1
            ),

            # Save best model
            ModelCheckpoint(
                filepath=self._get_checkpoint_path(),
                monitor='val_loss',
                save_best_only=True,
                save_weights_only=False,
                verbose=1
            ),

            # Adaptive learning rate
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            ),

            # TensorBoard logging
            TensorBoard(
                log_dir=self.config['tensorboard_dir'],
                histogram_freq=1
            )
        ]

        return callbacks

    def plot_training_history(self):
        """Visualize training curves"""
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

        # Loss curves
        ax1.plot(self.history.history['loss'], label='Train Loss')
        ax1.plot(self.history.history['val_loss'], label='Val Loss')
        ax1.set_title('Model Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)

        # MAE curves
        ax2.plot(self.history.history['mae'], label='Train MAE')
        ax2.plot(self.history.history['val_mae'], label='Val MAE')
        ax2.set_title('Mean Absolute Error')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('MAE')
        ax2.legend()
        ax2.grid(True)

        return fig
```

**Training Best Practices**:
1. **No shuffling**: Preserves temporal order
2. **Early stopping**: Prevents overfitting
3. **Checkpointing**: Saves best model based on validation loss
4. **Learning rate scheduling**: Adapts LR when validation plateaus
5. **TensorBoard**: Monitor training in real-time

#### 3.3 Predictor with Confidence Intervals
**File**: src/models/predictor.py
**Time**: 4 hours
**Output**: Predictions with uncertainty quantification

**Monte Carlo Dropout Approach**:
```python
class StockPredictor:
    def __init__(self, model, preprocessor, config):
        self.model = model
        self.preprocessor = preprocessor
        self.config = config

    def predict_next_day(self, recent_data, n_simulations=100):
        """
        Predict next day price with confidence intervals
        Uses Monte Carlo Dropout for uncertainty estimation
        """
        # Preprocess input
        X = self.preprocessor.prepare_input(recent_data)

        # Monte Carlo Dropout: Run multiple forward passes
        predictions = []
        for _ in range(n_simulations):
            # Dropout is active during inference
            pred = self.model(X, training=True)
            predictions.append(pred.numpy())

        predictions = np.array(predictions).squeeze()

        # Calculate statistics
        mean_pred = np.mean(predictions)
        std_pred = np.std(predictions)

        # Confidence intervals (95%)
        confidence_level = self.config['confidence_level']
        z_score = 1.96  # For 95% confidence

        lower_bound = mean_pred - z_score * std_pred
        upper_bound = mean_pred + z_score * std_pred

        # Denormalize predictions
        mean_pred = self.preprocessor.inverse_transform(mean_pred)
        lower_bound = self.preprocessor.inverse_transform(lower_bound)
        upper_bound = self.preprocessor.inverse_transform(upper_bound)

        return {
            'predicted_price': mean_pred,
            'confidence_lower': lower_bound,
            'confidence_upper': upper_bound,
            'std_dev': std_pred,
            'confidence_level': confidence_level
        }

    def batch_predict(self, data_dict):
        """Predict for multiple stocks"""
        results = {}
        for ticker, data in data_dict.items():
            results[ticker] = self.predict_next_day(data)
        return results
```

**Alternative: Quantile Regression**
```python
def predict_with_quantiles(self, recent_data):
    """Alternative method using quantile regression"""
    # Train 3 models: lower quantile (0.025), median (0.5), upper (0.975)
    # Provides direct prediction intervals without MC Dropout
```

**Confidence Interval Interpretation**:
- Narrow intervals (±1-2%): High confidence prediction
- Wide intervals (±5-10%): High uncertainty, reduce position size
- Confidence level: 95% means 19 out of 20 predictions should fall within bounds

---

### Phase 4: Evaluation & Risk Assessment (Days 5-6)

#### 4.1 Metrics Implementation
**File**: src/evaluation/metrics.py
**Time**: 3 hours
**Output**: Comprehensive performance metrics

**Metrics**:
```python
class PerformanceMetrics:
    @staticmethod
    def rmse(y_true, y_pred):
        """Root Mean Squared Error"""
        return np.sqrt(np.mean((y_true - y_pred) ** 2))

    @staticmethod
    def mae(y_true, y_pred):
        """Mean Absolute Error"""
        return np.mean(np.abs(y_true - y_pred))

    @staticmethod
    def mape(y_true, y_pred):
        """Mean Absolute Percentage Error"""
        return np.mean(np.abs((y_true - y_pred) / y_true)) * 100

    @staticmethod
    def r2_score(y_true, y_pred):
        """R-squared (coefficient of determination)"""
        from sklearn.metrics import r2_score
        return r2_score(y_true, y_pred)

    @staticmethod
    def directional_accuracy(y_true, y_pred):
        """
        Percentage of correct directional predictions
        Critical for trading: Did we predict up/down correctly?
        """
        true_direction = np.sign(np.diff(y_true))
        pred_direction = np.sign(y_pred[1:] - y_true[:-1])
        return np.mean(true_direction == pred_direction) * 100

    @staticmethod
    def calculate_all_metrics(y_true, y_pred):
        """Calculate all metrics at once"""
        return {
            'rmse': PerformanceMetrics.rmse(y_true, y_pred),
            'mae': PerformanceMetrics.mae(y_true, y_pred),
            'mape': PerformanceMetrics.mape(y_true, y_pred),
            'r2': PerformanceMetrics.r2_score(y_true, y_pred),
            'directional_accuracy': PerformanceMetrics.directional_accuracy(y_true, y_pred)
        }
```

**Metric Priorities for Trading**:
1. **Directional Accuracy** (most important): 55%+ is profitable
2. **RMSE**: Context-dependent (depends on stock price range)
3. **Sharpe Ratio**: Risk-adjusted performance
4. **Max Drawdown**: Worst-case scenario

#### 4.2 Backtesting Engine
**File**: src/evaluation/backtester.py
**Time**: 5 hours
**Output**: Realistic trading simulation

**Walk-Forward Validation**:
```python
class Backtester:
    def __init__(self, config, trading_config):
        self.config = config
        self.trading_config = trading_config
        self.trades = []
        self.portfolio_value = []

    def walk_forward_validation(self, data, model,
                                  train_window=504,  # 2 years
                                  test_window=21,    # 1 month
                                  step_size=21):     # Retrain monthly
        """
        Walk-forward validation process:
        1. Train on window 1 → Test on window 2
        2. Slide forward → Train on window 2 → Test on window 3
        3. Repeat...
        """
        results = []

        for start_idx in range(0, len(data) - train_window - test_window, step_size):
            # Split data
            train_end = start_idx + train_window
            test_end = train_end + test_window

            train_data = data[start_idx:train_end]
            test_data = data[train_end:test_end]

            # Retrain model
            model.train(train_data)

            # Make predictions on test period
            predictions = model.predict(test_data)

            # Simulate trading
            trades = self._simulate_trading(test_data, predictions)

            # Calculate metrics
            metrics = self._calculate_period_metrics(test_data, predictions, trades)
            results.append(metrics)

        return pd.DataFrame(results)

    def _simulate_trading(self, actual_prices, predictions):
        """
        Simulate trading based on predictions
        """
        capital = self.trading_config['initial_capital']
        position = 0  # Number of shares held
        trades = []

        for i in range(len(predictions)):
            current_price = actual_prices[i]
            predicted_price = predictions[i]

            # Calculate expected return
            expected_return = (predicted_price - current_price) / current_price

            # Trading signal
            signal = self._generate_signal(expected_return, predictions[i])

            if signal == 'BUY' and position == 0:
                # Enter long position
                shares_to_buy = self._calculate_position_size(capital, current_price)
                cost = shares_to_buy * current_price * (1 + self.trading_config['transaction_cost'])

                if cost <= capital:
                    position = shares_to_buy
                    capital -= cost
                    trades.append({
                        'date': actual_prices.index[i],
                        'action': 'BUY',
                        'price': current_price,
                        'shares': shares_to_buy,
                        'cost': cost
                    })

            elif signal == 'SELL' and position > 0:
                # Exit long position
                proceeds = position * current_price * (1 - self.trading_config['transaction_cost'])
                capital += proceeds

                trades.append({
                    'date': actual_prices.index[i],
                    'action': 'SELL',
                    'price': current_price,
                    'shares': position,
                    'proceeds': proceeds,
                    'pnl': proceeds - trades[-1]['cost'] if trades else 0
                })

                position = 0

        # Close position at end if still open
        if position > 0:
            final_value = position * actual_prices[-1]
            capital += final_value

        self.trades = trades
        self.portfolio_value = capital

        return trades

    def _generate_signal(self, expected_return, confidence):
        """Generate BUY/SELL/HOLD signal"""
        if (expected_return > self.trading_config['price_change_threshold'] and
            confidence > self.trading_config['confidence_threshold']):
            return 'BUY'
        elif (expected_return < -self.trading_config['price_change_threshold'] and
              confidence > self.trading_config['confidence_threshold']):
            return 'SELL'
        else:
            return 'HOLD'

    def _calculate_position_size(self, capital, price):
        """Calculate position size based on risk management"""
        max_position = capital * self.trading_config['max_position_size']
        shares = int(max_position / price)
        return shares

    def calculate_sharpe_ratio(self, returns):
        """Sharpe ratio: risk-adjusted return"""
        risk_free_rate = self.trading_config['risk_free_rate']
        excess_returns = returns - risk_free_rate / 252  # Daily risk-free rate
        return np.sqrt(252) * excess_returns.mean() / excess_returns.std()

    def calculate_max_drawdown(self, portfolio_values):
        """Maximum peak-to-trough decline"""
        peak = np.maximum.accumulate(portfolio_values)
        drawdown = (portfolio_values - peak) / peak
        return drawdown.min()

    def generate_report(self):
        """Generate comprehensive backtest report"""
        if not self.trades:
            return "No trades executed"

        trades_df = pd.DataFrame(self.trades)

        # Overall metrics
        total_return = (self.portfolio_value / self.trading_config['initial_capital'] - 1) * 100
        num_trades = len(trades_df)
        winning_trades = trades_df[trades_df['pnl'] > 0] if 'pnl' in trades_df else []
        win_rate = len(winning_trades) / num_trades * 100 if num_trades > 0 else 0

        report = f"""
        ==============================================
        BACKTEST REPORT
        ==============================================
        Initial Capital:    ${self.trading_config['initial_capital']:,.2f}
        Final Portfolio:    ${self.portfolio_value:,.2f}
        Total Return:       {total_return:.2f}%

        Number of Trades:   {num_trades}
        Winning Trades:     {len(winning_trades)}
        Win Rate:           {win_rate:.2f}%

        Transaction Costs:  {self.trading_config['transaction_cost']*100:.2f}%
        ==============================================
        """

        return report
```

**Backtesting Validation**:
- **No look-ahead bias**: Only use data available at prediction time
- **Realistic costs**: Include commissions, slippage, spread
- **Walk-forward**: Continuous retraining mimics production
- **Out-of-sample testing**: Never train on test data

#### 4.3 Risk Assessment
**File**: src/evaluation/risk_assessor.py
**Time**: 4 hours
**Output**: Comprehensive risk metrics

**Risk Metrics**:
```python
class RiskAssessor:
    def __init__(self, config):
        self.config = config

    def calculate_var(self, returns, confidence=0.95):
        """
        Value at Risk (VaR)
        Maximum expected loss over a given time period at a given confidence level
        """
        var = np.percentile(returns, (1 - confidence) * 100)
        return abs(var)

    def calculate_cvar(self, returns, confidence=0.95):
        """
        Conditional Value at Risk (CVaR) / Expected Shortfall
        Expected loss given that loss exceeds VaR
        """
        var = self.calculate_var(returns, confidence)
        cvar = returns[returns <= -var].mean()
        return abs(cvar)

    def calculate_volatility(self, returns, window=20):
        """Rolling volatility (annualized)"""
        rolling_vol = returns.rolling(window=window).std() * np.sqrt(252)
        return rolling_vol

    def stress_test(self, portfolio_value, scenarios):
        """
        Stress testing under extreme scenarios
        scenarios: dict of {scenario_name: return_shock}
        """
        results = {}
        for scenario, shock in scenarios.items():
            stressed_value = portfolio_value * (1 + shock)
            loss = portfolio_value - stressed_value
            results[scenario] = {
                'stressed_value': stressed_value,
                'loss': loss,
                'loss_pct': shock * 100
            }
        return results

    def calculate_beta(self, stock_returns, market_returns):
        """Beta: sensitivity to market movements"""
        covariance = np.cov(stock_returns, market_returns)[0][1]
        market_variance = np.var(market_returns)
        return covariance / market_variance

    def risk_adjusted_return(self, returns, risk_free_rate=0.03):
        """Sharpe, Sortino, Calmar ratios"""
        # Sharpe ratio
        excess_return = returns.mean() - risk_free_rate / 252
        sharpe = np.sqrt(252) * excess_return / returns.std()

        # Sortino ratio (only downside deviation)
        downside_returns = returns[returns < 0]
        sortino = np.sqrt(252) * excess_return / downside_returns.std()

        # Calmar ratio (return / max drawdown)
        cumulative_returns = (1 + returns).cumprod()
        max_dd = self._max_drawdown(cumulative_returns)
        calmar = (cumulative_returns.iloc[-1] - 1) / abs(max_dd)

        return {
            'sharpe_ratio': sharpe,
            'sortino_ratio': sortino,
            'calmar_ratio': calmar
        }

    @staticmethod
    def _max_drawdown(cumulative_returns):
        """Helper: calculate maximum drawdown"""
        peak = cumulative_returns.expanding(min_periods=1).max()
        drawdown = (cumulative_returns - peak) / peak
        return drawdown.min()
```

**Risk Management Rules**:
1. **VaR 95%**: Expect to lose no more than VaR on 95% of days
2. **CVaR**: Average loss on worst 5% of days
3. **Max Drawdown < 20%**: Circuit breaker to stop trading
4. **Sharpe > 1.0**: Minimum risk-adjusted return
5. **Dynamic position sizing**: Reduce size in high volatility

---

### Phase 5: Jupyter Notebooks (Day 7)

#### 5.1 Data Exploration Notebook
**File**: notebooks/01_data_exploration.ipynb
**Time**: 2 hours

**Contents**:
```markdown
# 01 - Data Exploration

## Objectives
- Load and inspect stock data
- Identify patterns and seasonality
- Check data quality
- Test for stationarity

## Sections
1. Data Loading
   - Fetch data for multiple tickers (AAPL, GOOGL, MSFT, TSLA)
   - Inspect structure (OHLCV columns)

2. Descriptive Statistics
   - Price ranges, volatility
   - Volume analysis
   - Missing data assessment

3. Visualizations
   - Candlestick charts
   - Volume bars
   - Correlation heatmap between stocks

4. Stationarity Tests
   - Augmented Dickey-Fuller (ADF) test
   - Autocorrelation (ACF) and Partial Autocorrelation (PACF)
   - Interpretation for LSTM modeling

5. Market Events Analysis
   - Identify major price movements
   - Overlay news events (manual annotation)
```

#### 5.2 Feature Engineering Notebook
**File**: notebooks/02_feature_engineering.ipynb
**Time**: 2 hours

**Contents**:
```markdown
# 02 - Feature Engineering

## Objectives
- Generate technical indicators
- Analyze feature importance
- Validate feature quality

## Sections
1. Technical Indicators Calculation
   - Compute all indicators (SMA, RSI, MACD, etc.)
   - Visualize indicators vs price

2. Feature Correlation
   - Correlation matrix
   - Remove redundant features (>0.95 correlation)

3. Feature Importance
   - Train simple Random Forest model
   - Extract feature importance scores
   - Select top 20 features

4. Feature Distribution
   - Histograms of all features
   - Check for outliers
   - Normalization preview

5. Feature Engineering Validation
   - Lag feature analysis
   - Temporal feature effectiveness
```

#### 5.3 Model Training Notebook
**File**: notebooks/03_model_training.ipynb
**Time**: 3 hours

**Contents**:
```markdown
# 03 - Model Training

## Objectives
- Train LSTM model
- Hyperparameter tuning
- Model comparison

## Sections
1. Data Preparation
   - Load preprocessed data
   - Create train/val/test splits
   - Generate sequences

2. Baseline Model
   - Simple LSTM (1 layer)
   - Establish baseline performance

3. Full Model Training
   - 3-layer LSTM architecture
   - Training curves (loss, MAE)
   - Early stopping analysis

4. Hyperparameter Tuning
   - Experiment with:
     - Sequence length (30, 60, 90 days)
     - LSTM units (64, 128, 256)
     - Dropout rate (0.1, 0.2, 0.3)
     - Learning rate (0.001, 0.0005, 0.0001)
   - Compare validation performance

5. Overfitting Analysis
   - Train vs validation curves
   - Regularization effectiveness
   - Final model selection

6. Model Interpretation
   - Prediction examples
   - Error analysis (when does it fail?)
```

#### 5.4 Backtesting Notebook
**File**: notebooks/04_backtesting.ipynb
**Time**: 3 hours

**Contents**:
```markdown
# 04 - Backtesting & Evaluation

## Objectives
- Validate model on historical data
- Simulate trading strategies
- Compare with benchmarks

## Sections
1. Test Set Evaluation
   - Predictions vs actual prices
   - Calculate all metrics (RMSE, MAE, directional accuracy)

2. Walk-Forward Validation
   - Monthly retraining simulation
   - Out-of-sample performance over time

3. Trading Strategy Simulation
   - Implement buy/sell rules
   - Calculate P&L
   - Visualize trades on price chart

4. Risk Metrics
   - Sharpe ratio
   - Maximum drawdown
   - Value at Risk

5. Benchmark Comparison
   - Buy-and-hold strategy
   - Simple moving average crossover
   - Our LSTM strategy
   - Side-by-side comparison table

6. Failure Analysis
   - Identify worst predictions
   - Correlation with market events (volatility spikes, news)
   - Recommendations for improvement
```

---

### Phase 6: Streamlit Dashboard (Days 8-9)

#### 6.1 Main Application
**File**: dashboard/app.py
**Time**: 3 hours

**Structure**:
```python
import streamlit as st
import sys
sys.path.append('..')
from src.data.data_fetcher import StockDataFetcher
from src.models.predictor import StockPredictor

# Page config
st.set_page_config(
    page_title="Stock Price Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Sidebar
st.sidebar.title("Stock Price Predictor 📈")
st.sidebar.markdown("---")

# Stock ticker input
ticker = st.sidebar.text_input("Enter Stock Ticker", value="AAPL")
ticker = ticker.upper()

# Date range
from datetime import datetime, timedelta
end_date = datetime.now()
start_date = end_date - timedelta(days=365)

# Load model button
if st.sidebar.button("Load Model"):
    with st.spinner("Loading model..."):
        # Load saved model
        pass

# Main content
st.title(f"📊 {ticker} Stock Prediction Dashboard")
st.markdown("### AI-Powered Next-Day Price Forecasting")

# Navigation
page = st.sidebar.radio(
    "Navigation",
    ["🎯 Prediction", "📈 Historical Analysis", "⚠️ Risk Assessment"]
)

# Route to pages
if page == "🎯 Prediction":
    from pages import prediction
    prediction.show(ticker)
elif page == "📈 Historical Analysis":
    from pages import historical
    historical.show(ticker)
else:
    from pages import risk
    risk.show(ticker)
```

#### 6.2 Prediction Page
**File**: dashboard/pages/prediction.py
**Time**: 4 hours

**Layout**:
```python
def show(ticker):
    """Real-time prediction page"""

    # Fetch latest data
    @st.cache_data(ttl=3600)  # Cache for 1 hour
    def load_data(ticker):
        fetcher = StockDataFetcher()
        return fetcher.fetch(ticker, start_date='2020-01-01')

    data = load_data(ticker)

    # Current price
    current_price = data['Close'].iloc[-1]

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            label="Current Price",
            value=f"${current_price:.2f}",
            delta=f"{(current_price - data['Close'].iloc[-2]):.2f}"
        )

    # Make prediction
    if st.button("🔮 Predict Next Day", type="primary"):
        with st.spinner("Running LSTM model..."):
            # Load model and predict
            predictor = load_predictor(ticker)
            result = predictor.predict_next_day(data)

            predicted_price = result['predicted_price']
            lower = result['confidence_lower']
            upper = result['confidence_upper']

            # Display prediction
            with col2:
                st.metric(
                    label="Predicted Price",
                    value=f"${predicted_price:.2f}",
                    delta=f"{(predicted_price - current_price):.2f}"
                )

            with col3:
                change_pct = (predicted_price - current_price) / current_price * 100
                st.metric(
                    label="Expected Change",
                    value=f"{change_pct:.2f}%"
                )

            # Confidence interval
            st.markdown("### 95% Confidence Interval")
            st.info(f"Price range: ${lower:.2f} - ${upper:.2f}")

            # Trading signal
            st.markdown("### Trading Signal")
            signal = generate_signal(change_pct, result)

            if signal == "BUY":
                st.success("🟢 **BUY** - Model predicts upward movement")
            elif signal == "SELL":
                st.error("🔴 **SELL** - Model predicts downward movement")
            else:
                st.warning("🟡 **HOLD** - Insufficient signal strength")

            # Visualization
            fig = plot_prediction_chart(data, predicted_price, lower, upper)
            st.plotly_chart(fig, use_container_width=True)

    # Historical price chart
    st.markdown("### Historical Prices")
    fig_history = plot_price_history(data)
    st.plotly_chart(fig_history, use_container_width=True)

@st.cache_resource
def load_predictor(ticker):
    """Load trained model (cached)"""
    # Implementation
    pass

def generate_signal(change_pct, prediction_result):
    """Generate trading signal"""
    if change_pct > 2.0 and prediction_result['std_dev'] < 0.1:
        return "BUY"
    elif change_pct < -2.0 and prediction_result['std_dev'] < 0.1:
        return "SELL"
    else:
        return "HOLD"
```

#### 6.3 Historical Analysis Page
**File**: dashboard/pages/historical.py
**Time**: 3 hours

**Layout**:
```python
def show(ticker):
    """Historical prediction accuracy page"""

    st.header("📈 Historical Performance Analysis")

    # Load historical predictions
    historical_preds = load_historical_predictions(ticker)

    if historical_preds is None:
        st.warning("No historical data available. Run backtesting first.")
        return

    # Metrics cards
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        rmse = calculate_rmse(historical_preds)
        st.metric("RMSE", f"${rmse:.2f}")

    with col2:
        mae = calculate_mae(historical_preds)
        st.metric("MAE", f"${mae:.2f}")

    with col3:
        dir_acc = calculate_directional_accuracy(historical_preds)
        st.metric("Directional Accuracy", f"{dir_acc:.1f}%")

    with col4:
        mape = calculate_mape(historical_preds)
        st.metric("MAPE", f"{mape:.2f}%")

    # Actual vs Predicted chart
    st.markdown("### Actual vs Predicted Prices")
    fig = plot_actual_vs_predicted(historical_preds)
    st.plotly_chart(fig, use_container_width=True)

    # Error distribution
    st.markdown("### Prediction Error Distribution")
    col1, col2 = st.columns(2)

    with col1:
        fig_error_hist = plot_error_histogram(historical_preds)
        st.plotly_chart(fig_error_hist, use_container_width=True)

    with col2:
        fig_error_time = plot_error_over_time(historical_preds)
        st.plotly_chart(fig_error_time, use_container_width=True)

    # Detailed results table
    st.markdown("### Detailed Predictions")
    st.dataframe(
        historical_preds[['Date', 'Actual', 'Predicted', 'Error', 'Error %']],
        use_container_width=True
    )
```

#### 6.4 Risk Assessment Page
**File**: dashboard/pages/risk.py
**Time**: 3 hours

**Layout**:
```python
def show(ticker):
    """Risk assessment page"""

    st.header("⚠️ Risk Assessment & Portfolio Metrics")

    # Load data
    data = load_data(ticker)
    returns = data['Close'].pct_change().dropna()

    # Risk metrics
    col1, col2, col3 = st.columns(3)

    with col1:
        vol = calculate_volatility(returns)
        st.metric("Volatility (Annual)", f"{vol*100:.2f}%")

    with col2:
        sharpe = calculate_sharpe(returns)
        st.metric("Sharpe Ratio", f"{sharpe:.2f}")

    with col3:
        max_dd = calculate_max_drawdown(data['Close'])
        st.metric("Max Drawdown", f"{max_dd*100:.2f}%")

    # VaR analysis
    st.markdown("### Value at Risk (VaR)")
    var_95 = calculate_var(returns, 0.95)
    var_99 = calculate_var(returns, 0.99)

    col1, col2 = st.columns(2)
    col1.metric("VaR 95%", f"{var_95*100:.2f}%")
    col2.metric("VaR 99%", f"{var_99*100:.2f}%")

    st.info(f"📊 With 95% confidence, maximum daily loss won't exceed {var_95*100:.2f}%")

    # Volatility chart
    st.markdown("### 30-Day Rolling Volatility")
    fig_vol = plot_rolling_volatility(returns)
    st.plotly_chart(fig_vol, use_container_width=True)

    # Drawdown chart
    st.markdown("### Drawdown Analysis")
    fig_dd = plot_drawdown(data['Close'])
    st.plotly_chart(fig_dd, use_container_width=True)

    # Returns distribution
    st.markdown("### Returns Distribution")
    fig_returns = plot_returns_distribution(returns)
    st.plotly_chart(fig_returns, use_container_width=True)

    # Risk recommendations
    st.markdown("### Risk Management Recommendations")

    risk_level = assess_risk_level(vol, sharpe, max_dd)

    if risk_level == "LOW":
        st.success("✅ **Low Risk** - Suitable for conservative portfolios")
    elif risk_level == "MEDIUM":
        st.warning("⚠️ **Medium Risk** - Moderate position sizing recommended")
    else:
        st.error("🔴 **High Risk** - Consider reducing exposure or using stop-loss")
```

#### 6.5 Chart Components
**File**: dashboard/components/charts.py
**Time**: 2 hours

**Reusable chart functions**:
```python
import plotly.graph_objects as go
import plotly.express as px

def plot_price_history(data):
    """Candlestick chart with volume"""
    fig = go.Figure()

    # Candlestick
    fig.add_trace(go.Candlestick(
        x=data.index,
        open=data['Open'],
        high=data['High'],
        low=data['Low'],
        close=data['Close'],
        name='Price'
    ))

    fig.update_layout(
        title="Price History",
        xaxis_title="Date",
        yaxis_title="Price ($)",
        template="plotly_dark",
        height=600
    )

    return fig

def plot_prediction_chart(data, predicted_price, lower, upper):
    """Price chart with prediction and confidence bands"""
    fig = go.Figure()

    # Historical prices
    fig.add_trace(go.Scatter(
        x=data.index,
        y=data['Close'],
        mode='lines',
        name='Actual Price',
        line=dict(color='blue', width=2)
    ))

    # Predicted price (next day)
    next_date = data.index[-1] + pd.Timedelta(days=1)

    fig.add_trace(go.Scatter(
        x=[data.index[-1], next_date],
        y=[data['Close'].iloc[-1], predicted_price],
        mode='lines+markers',
        name='Prediction',
        line=dict(color='red', width=2, dash='dash'),
        marker=dict(size=10)
    ))

    # Confidence interval
    fig.add_trace(go.Scatter(
        x=[next_date, next_date],
        y=[lower, upper],
        mode='markers+lines',
        name='95% CI',
        line=dict(color='orange', width=0),
        marker=dict(size=0),
        showlegend=False
    ))

    # Shaded confidence region
    fig.add_shape(
        type="rect",
        x0=next_date, x1=next_date,
        y0=lower, y1=upper,
        fillcolor="orange",
        opacity=0.3,
        line=dict(width=0)
    )

    fig.update_layout(
        title="Next-Day Prediction with Confidence Interval",
        xaxis_title="Date",
        yaxis_title="Price ($)",
        template="plotly_dark",
        height=500
    )

    return fig

def plot_actual_vs_predicted(historical_preds):
    """Scatter plot of actual vs predicted prices"""
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=historical_preds['Actual'],
        y=historical_preds['Predicted'],
        mode='markers',
        marker=dict(
            size=8,
            color=historical_preds['Error'],
            colorscale='RdYlGn_r',
            showscale=True,
            colorbar=dict(title="Error")
        ),
        text=historical_preds['Date'],
        hovertemplate='<b>Date:</b> %{text}<br><b>Actual:</b> $%{x:.2f}<br><b>Predicted:</b> $%{y:.2f}<extra></extra>'
    ))

    # Perfect prediction line
    min_val = min(historical_preds['Actual'].min(), historical_preds['Predicted'].min())
    max_val = max(historical_preds['Actual'].max(), historical_preds['Predicted'].max())

    fig.add_trace(go.Scatter(
        x=[min_val, max_val],
        y=[min_val, max_val],
        mode='lines',
        name='Perfect Prediction',
        line=dict(color='white', width=2, dash='dash')
    ))

    fig.update_layout(
        title="Actual vs Predicted Prices",
        xaxis_title="Actual Price ($)",
        yaxis_title="Predicted Price ($)",
        template="plotly_dark",
        height=500
    )

    return fig
```

---

### Phase 7: CLI Scripts & Testing (Day 10)

#### 7.1 Training Script
**File**: scripts/train_model.py
**Time**: 2 hours

**Implementation**:
```python
#!/usr/bin/env python3
"""
Train LSTM model for stock price prediction

Usage:
    python train_model.py --ticker AAPL --start-date 2020-01-01 --epochs 100
"""

import argparse
import sys
sys.path.append('..')

from src.data.data_fetcher import StockDataFetcher
from src.data.feature_engineer import FeatureEngineer
from src.data.preprocessor import DataPreprocessor
from src.models.lstm_model import LSTMModel
from src.models.trainer import ModelTrainer
from src.utils.logger import setup_logger
import yaml

def parse_args():
    parser = argparse.ArgumentParser(description='Train LSTM stock prediction model')

    parser.add_argument('--ticker', type=str, required=True,
                        help='Stock ticker symbol (e.g., AAPL)')
    parser.add_argument('--start-date', type=str, default='2019-01-01',
                        help='Start date for training data (YYYY-MM-DD)')
    parser.add_argument('--end-date', type=str, default=None,
                        help='End date for training data (default: today)')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size for training')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                        help='Path to configuration file')
    parser.add_argument('--output', type=str, default=None,
                        help='Output path for trained model')
    parser.add_argument('--test-mode', action='store_true',
                        help='Run in test mode with minimal epochs')

    return parser.parse_args()

def main():
    args = parse_args()

    # Setup logger
    logger = setup_logger('train_model')
    logger.info(f"Starting training for {args.ticker}")

    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # Override config with command-line args
    if args.epochs:
        config['model']['epochs'] = args.epochs
    if args.batch_size:
        config['model']['batch_size'] = args.batch_size

    if args.test_mode:
        logger.info("Running in test mode")
        config['model']['epochs'] = 5

    try:
        # Step 1: Fetch data
        logger.info("Fetching stock data...")
        fetcher = StockDataFetcher()
        data = fetcher.fetch(
            args.ticker,
            start_date=args.start_date,
            end_date=args.end_date
        )
        logger.info(f"Fetched {len(data)} days of data")

        # Step 2: Feature engineering
        logger.info("Engineering features...")
        engineer = FeatureEngineer(config)
        features = engineer.create_features(data)
        logger.info(f"Created {features.shape[1]} features")

        # Step 3: Preprocessing
        logger.info("Preprocessing data...")
        preprocessor = DataPreprocessor(config)
        X_train, y_train, X_val, y_val, X_test, y_test = preprocessor.prepare_data(features)
        logger.info(f"Training set shape: {X_train.shape}")

        # Step 4: Build model
        logger.info("Building LSTM model...")
        model = LSTMModel(config)
        model.build_model(input_shape=(X_train.shape[1], X_train.shape[2]))
        model.compile_model()
        logger.info("Model architecture:")
        logger.info(model.summary())

        # Step 5: Train model
        logger.info("Starting training...")
        trainer = ModelTrainer(model, config)
        history = trainer.train(X_train, y_train, X_val, y_val)

        # Step 6: Evaluate on test set
        logger.info("Evaluating on test set...")
        test_loss, test_mae, test_mape = model.model.evaluate(X_test, y_test, verbose=0)
        logger.info(f"Test Loss: {test_loss:.4f}")
        logger.info(f"Test MAE: {test_mae:.4f}")
        logger.info(f"Test MAPE: {test_mape:.2f}%")

        # Step 7: Save model
        output_path = args.output or f"models/saved_models/{args.ticker}_model.h5"
        model.save(output_path)
        preprocessor.save(output_path.replace('.h5', '_scaler.pkl'))
        logger.info(f"Model saved to {output_path}")

        logger.info("Training completed successfully!")

    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        raise

if __name__ == '__main__':
    main()
```

#### 7.2 Prediction Script
**File**: scripts/predict.py
**Time**: 1 hour

**Implementation**:
```python
#!/usr/bin/env python3
"""
Make next-day price prediction for a stock

Usage:
    python predict.py --ticker AAPL --model models/saved_models/AAPL_model.h5
"""

import argparse
import sys
sys.path.append('..')

from src.data.data_fetcher import StockDataFetcher
from src.models.predictor import StockPredictor
from src.utils.logger import setup_logger

def parse_args():
    parser = argparse.ArgumentParser(description='Predict next-day stock price')

    parser.add_argument('--ticker', type=str, required=True,
                        help='Stock ticker symbol')
    parser.add_argument('--model', type=str, required=True,
                        help='Path to trained model')
    parser.add_argument('--days-back', type=int, default=60,
                        help='Number of days of history to use')

    return parser.parse_args()

def main():
    args = parse_args()
    logger = setup_logger('predict')

    try:
        # Fetch recent data
        logger.info(f"Fetching recent data for {args.ticker}...")
        fetcher = StockDataFetcher()
        data = fetcher.fetch_recent(args.ticker, days=args.days_back + 30)

        current_price = data['Close'].iloc[-1]
        logger.info(f"Current price: ${current_price:.2f}")

        # Load model and predict
        logger.info("Loading model...")
        predictor = StockPredictor.load(args.model)

        logger.info("Making prediction...")
        result = predictor.predict_next_day(data)

        # Display results
        print("\n" + "="*60)
        print(f"PREDICTION FOR {args.ticker}")
        print("="*60)
        print(f"Current Price:       ${current_price:.2f}")
        print(f"Predicted Price:     ${result['predicted_price']:.2f}")
        print(f"Expected Change:     ${result['predicted_price'] - current_price:.2f} ({((result['predicted_price'] / current_price - 1) * 100):.2f}%)")
        print(f"\n95% Confidence Interval:")
        print(f"  Lower Bound:       ${result['confidence_lower']:.2f}")
        print(f"  Upper Bound:       ${result['confidence_upper']:.2f}")
        print(f"\nStandard Deviation:  ${result['std_dev']:.2f}")

        # Trading signal
        change_pct = (result['predicted_price'] / current_price - 1) * 100
        if change_pct > 2.0:
            signal = "🟢 BUY"
        elif change_pct < -2.0:
            signal = "🔴 SELL"
        else:
            signal = "🟡 HOLD"

        print(f"\nTrading Signal:      {signal}")
        print("="*60 + "\n")

    except Exception as e:
        logger.error(f"Prediction failed: {str(e)}")
        raise

if __name__ == '__main__':
    main()
```

#### 7.3 Backtesting Script
**File**: scripts/backtest.py
**Time**: 2 hours

**Implementation**:
```python
#!/usr/bin/env python3
"""
Run backtesting on historical data

Usage:
    python backtest.py --ticker AAPL --start-date 2023-01-01
"""

import argparse
import sys
sys.path.append('..')

from src.evaluation.backtester import Backtester
from src.data.data_fetcher import StockDataFetcher
from src.models.predictor import StockPredictor
from src.utils.logger import setup_logger
import yaml

def parse_args():
    parser = argparse.ArgumentParser(description='Backtest trading strategy')

    parser.add_argument('--ticker', type=str, required=True,
                        help='Stock ticker symbol')
    parser.add_argument('--model', type=str, required=True,
                        help='Path to trained model')
    parser.add_argument('--start-date', type=str, required=True,
                        help='Backtest start date (YYYY-MM-DD)')
    parser.add_argument('--end-date', type=str, default=None,
                        help='Backtest end date (default: today)')
    parser.add_argument('--initial-capital', type=float, default=100000,
                        help='Initial capital for backtesting')
    parser.add_argument('--config', type=str, default='config/trading_config.yaml',
                        help='Path to trading configuration')

    return parser.parse_args()

def main():
    args = parse_args()
    logger = setup_logger('backtest')

    # Load configuration
    with open(args.config, 'r') as f:
        trading_config = yaml.safe_load(f)

    trading_config['backtest']['initial_capital'] = args.initial_capital

    try:
        # Fetch data
        logger.info(f"Fetching backtest data for {args.ticker}...")
        fetcher = StockDataFetcher()
        data = fetcher.fetch(
            args.ticker,
            start_date=args.start_date,
            end_date=args.end_date
        )

        # Load model
        logger.info("Loading model...")
        predictor = StockPredictor.load(args.model)

        # Run backtesting
        logger.info("Running backtesting...")
        backtester = Backtester(trading_config)
        results = backtester.walk_forward_validation(data, predictor)

        # Generate report
        report = backtester.generate_report()
        print(report)

        # Save results
        output_file = f"data/predictions/{args.ticker}_backtest_results.csv"
        results.to_csv(output_file, index=False)
        logger.info(f"Results saved to {output_file}")

    except Exception as e:
        logger.error(f"Backtesting failed: {str(e)}")
        raise

if __name__ == '__main__':
    main()
```

#### 7.4 Unit Tests
**Files**: tests/test_*.py
**Time**: 3 hours

**Test Structure**:
```python
# tests/test_data_fetcher.py
import pytest
from src.data.data_fetcher import StockDataFetcher

def test_fetch_valid_ticker():
    fetcher = StockDataFetcher()
    data = fetcher.fetch('AAPL', '2020-01-01', '2020-12-31')
    assert len(data) > 0
    assert 'Close' in data.columns

def test_fetch_invalid_ticker():
    fetcher = StockDataFetcher()
    with pytest.raises(ValueError):
        fetcher.fetch('INVALID_TICKER')

# tests/test_feature_engineer.py
def test_create_features():
    # Test feature creation
    pass

# tests/test_model.py
def test_model_build():
    # Test model architecture
    pass

def test_model_predict_shape():
    # Test prediction output shape
    pass
```

---

## Technical Specifications

### Model Architecture Details

**LSTM Configuration**:
- **Input shape**: `(batch_size, 60, num_features)`
- **Layer 1**: LSTM(128 units, return_sequences=True)
- **Layer 2**: LSTM(64 units, return_sequences=True)
- **Layer 3**: LSTM(32 units, return_sequences=False)
- **Dense**: 16 units, ReLU activation
- **Output**: 1 unit, Linear activation
- **Dropout**: 0.2 after each LSTM layer

**Training Configuration**:
- **Optimizer**: Adam (learning_rate=0.001)
- **Loss**: Mean Squared Error (MSE)
- **Metrics**: MAE, MAPE
- **Batch size**: 32
- **Epochs**: 100 (with early stopping)
- **Validation split**: 15%

### Feature Engineering Details

**Total Features**: ~35-40 features

1. **Price Features** (5):
   - Open, High, Low, Close, Volume

2. **Returns** (2):
   - Simple returns
   - Log returns

3. **Moving Averages** (5):
   - SMA 10, 20, 50
   - EMA 12, 26

4. **Momentum Indicators** (5):
   - RSI 14
   - MACD, MACD signal, MACD histogram
   - Stochastic %K, %D

5. **Volatility Indicators** (4):
   - Bollinger Bands (upper, middle, lower)
   - ATR 14

6. **Volume Indicators** (2):
   - OBV
   - Volume SMA

7. **Temporal Features** (6):
   - Day of week (sin, cos)
   - Month (sin, cos)
   - Quarter
   - Is month end

8. **Lag Features** (5):
   - Close price lags (1, 2, 3, 5, 10 days)

### Performance Targets

| Metric | Target | Minimum Acceptable |
|--------|--------|-------------------|
| RMSE | < 5% of avg price | < 10% |
| MAE | < 3% of avg price | < 7% |
| Directional Accuracy | > 60% | > 55% |
| Sharpe Ratio | > 1.5 | > 1.0 |
| Max Drawdown | < 15% | < 20% |
| Win Rate | > 60% | > 55% |

### Data Requirements

**Minimum Training Data**: 2 years (504 trading days)
**Recommended**: 3-5 years
**Validation Period**: 3-6 months
**Test Period**: 3-6 months

---

## Risk Assessment

### Technical Risks

1. **Overfitting**
   - **Risk**: High
   - **Mitigation**: Dropout layers, early stopping, walk-forward validation
   - **Monitoring**: Compare train vs validation loss

2. **Data Quality**
   - **Risk**: Medium
   - **Mitigation**: Data validation, outlier detection, gap filling
   - **Monitoring**: Check for missing values, price anomalies

3. **API Rate Limiting**
   - **Risk**: Low
   - **Mitigation**: Data caching, exponential backoff, batch downloads
   - **Monitoring**: Log API errors

4. **Model Degradation**
   - **Risk**: High (market regime changes)
   - **Mitigation**: Regular retraining, accuracy monitoring, ensemble models
   - **Monitoring**: Track rolling 30-day accuracy

### Financial Risks

1. **Model Uncertainty**
   - **Risk**: High
   - **Mitigation**: Confidence intervals, position sizing based on uncertainty
   - **Impact**: Reduced losses on uncertain predictions

2. **Market Volatility**
   - **Risk**: High
   - **Mitigation**: Volatility-adjusted position sizing, stop-loss orders
   - **Impact**: Limit drawdowns during volatile periods

3. **Black Swan Events**
   - **Risk**: Low frequency, high impact
   - **Mitigation**: Max position limits, diversification, VaR limits
   - **Impact**: Catastrophic if unmanaged

4. **Transaction Costs**
   - **Risk**: Medium
   - **Mitigation**: Model transaction costs in backtesting, minimum trade size
   - **Impact**: Reduces realized returns by 0.1-0.5% per trade

---

## Testing Strategy

### Unit Tests
- **Coverage target**: >80%
- **Components**: All src/ modules
- **Tools**: pytest, pytest-cov

### Integration Tests
- End-to-end pipeline tests
- Data fetcher → Features → Model → Prediction

### Validation Tests
- **Walk-forward validation**: Essential
- **Out-of-sample testing**: Never train on test data
- **Cross-validation**: Time series cross-validation

### Performance Tests
- Prediction latency: < 5 seconds
- Training time: < 30 minutes on GPU
- Dashboard load time: < 3 seconds

---

## Deployment Plan

### Local Development
1. Install dependencies: `pip install -r requirements.txt`
2. Configure settings: Edit `config/*.yaml`
3. Train model: `python scripts/train_model.py --ticker AAPL`
4. Launch dashboard: `streamlit run dashboard/app.py`

### Production Deployment

#### Option 1: Streamlit Cloud
- Push to GitHub
- Connect Streamlit Cloud to repository
- Set secrets in Streamlit dashboard
- Deploy automatically

#### Option 2: Docker
```dockerfile
FROM python:3.10-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8501
CMD ["streamlit", "run", "dashboard/app.py", "--server.port=8501"]
```

#### Option 3: AWS/GCP/Azure
- **Compute**: EC2/Compute Engine/VM
- **Storage**: S3/GCS/Blob Storage for models
- **Scheduling**: CloudWatch Events/Cloud Scheduler for retraining
- **Monitoring**: CloudWatch/Stackdriver/Monitor

---

## Maintenance & Monitoring

### Daily Tasks
- [ ] Fetch latest stock data
- [ ] Make next-day predictions
- [ ] Monitor prediction accuracy
- [ ] Check for API errors

### Weekly Tasks
- [ ] Review prediction performance
- [ ] Update dashboard metrics
- [ ] Check model drift

### Monthly Tasks
- [ ] Retrain models
- [ ] Update technical indicators
- [ ] Backtest on new data
- [ ] Review risk metrics

### Quarterly Tasks
- [ ] Comprehensive model evaluation
- [ ] Feature engineering improvements
- [ ] Architecture updates
- [ ] Security audit

---

## Success Metrics

### Technical Metrics
- ✅ All tests passing (>80% coverage)
- ✅ Prediction latency < 5 seconds
- ✅ Training time < 30 minutes
- ✅ RMSE < 10% of average price

### Business Metrics
- ✅ Directional accuracy > 55%
- ✅ Sharpe ratio > 1.0
- ✅ Max drawdown < 20%
- ✅ Positive cumulative returns vs buy-and-hold

### User Experience Metrics
- ✅ Dashboard load time < 3 seconds
- ✅ Intuitive UI/UX
- ✅ Clear documentation
- ✅ Error handling and user feedback

---

## Appendices

### A. Glossary

- **LSTM**: Long Short-Term Memory neural network
- **RMSE**: Root Mean Squared Error
- **MAE**: Mean Absolute Error
- **MAPE**: Mean Absolute Percentage Error
- **Sharpe Ratio**: Risk-adjusted return metric
- **VaR**: Value at Risk
- **Directional Accuracy**: % of correct up/down predictions
- **Walk-Forward Validation**: Time series cross-validation method

### B. References

1. [Hochreiter & Schmidhuber (1997) - LSTM](https://www.bioinf.jku.at/publications/older/2604.pdf)
2. [yfinance Documentation](https://pypi.org/project/yfinance/)
3. [Technical Analysis Library](https://github.com/bukosabino/ta)
4. [Streamlit Documentation](https://docs.streamlit.io/)
5. [TensorFlow/Keras Guide](https://www.tensorflow.org/guide/keras)

### C. Future Enhancements

1. **Multi-step predictions**: Predict 5, 10, 30 days ahead
2. **Attention mechanisms**: Add attention layers to LSTM
3. **Sentiment analysis**: Incorporate news sentiment
4. **Multi-asset predictions**: Predict multiple stocks simultaneously
5. **Reinforcement learning**: RL-based trading agent
6. **Real-time data**: WebSocket integration for live prices
7. **Mobile app**: React Native mobile dashboard
8. **Email alerts**: Automated trading signals
9. **Portfolio optimization**: Multi-stock portfolio allocation
10. **Market regime detection**: Identify bull/bear/sideways markets

---

**Document Version**: 1.0
**Last Updated**: 2024
**Author**: AI/ML Team
**Status**: Ready for Implementation
