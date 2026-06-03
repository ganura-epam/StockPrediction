"""
Feature Engineer
Creates technical indicators and additional features for stock prediction.
"""

import pandas as pd
import numpy as np
from typing import Optional, List
import logging

# Try to import pandas_ta, if not available, implement indicators manually
try:
    import pandas_ta as ta
    HAS_PANDAS_TA = True
except ImportError:
    HAS_PANDAS_TA = False
    logging.warning("pandas_ta not installed. Using manual implementations.")

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Creates technical indicators and features for stock price prediction.

    Features:
    - Trend indicators (SMA, EMA, MACD)
    - Momentum indicators (RSI, Stochastic)
    - Volatility indicators (Bollinger Bands, ATR)
    - Volume indicators (OBV, Volume SMA)
    - Price-based features (returns, ranges)
    - Temporal features (day of week, month)
    """

    def __init__(self, config: Optional[dict] = None):
        """
        Initialize feature engineer.

        Args:
            config: Configuration dictionary
        """
        self.config = config
        if config and 'features' in config:
            self.indicators_config = config['features'].get('technical_indicators', [])
        else:
            # Default indicators
            self.indicators_config = [
                'SMA_10', 'SMA_20', 'SMA_50',
                'EMA_12', 'EMA_26',
                'RSI_14', 'MACD',
                'BB_upper', 'BB_lower',
                'ATR_14', 'OBV'
            ]

        logger.info(f"FeatureEngineer initialized with {len(self.indicators_config)} indicators")

    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create all features from raw OHLCV data.

        Args:
            df: DataFrame with columns: Open, High, Low, Close, Volume

        Returns:
            DataFrame with added technical indicators and features
        """
        logger.info(f"Creating features for {len(df)} rows")

        # Make a copy to avoid modifying original
        df = df.copy()

        # Validate required columns
        required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        missing = [col for col in required_cols if col not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        # Add technical indicators
        df = self._add_trend_indicators(df)
        df = self._add_momentum_indicators(df)
        df = self._add_volatility_indicators(df)
        df = self._add_volume_indicators(df)

        # Add price-based features
        df = self._add_price_features(df)

        # Add temporal features
        df = self._add_temporal_features(df)

        # Drop initial NaN rows (from indicators with lookback periods)
        initial_len = len(df)
        df = df.dropna()
        final_len = len(df)

        logger.info(f"Feature creation complete. Dropped {initial_len - final_len} rows with NaN")
        logger.info(f"Final shape: {df.shape}")

        return df

    def _add_trend_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add trend-following indicators (SMA, EMA, MACD)"""

        if HAS_PANDAS_TA:
            # Use pandas_ta for efficient calculations
            df['SMA_10'] = ta.sma(df['Close'], length=10)
            df['SMA_20'] = ta.sma(df['Close'], length=20)
            df['SMA_50'] = ta.sma(df['Close'], length=50)
            df['EMA_12'] = ta.ema(df['Close'], length=12)
            df['EMA_26'] = ta.ema(df['Close'], length=26)

            # MACD
            macd = ta.macd(df['Close'])
            if macd is not None:
                df = pd.concat([df, macd], axis=1)
        else:
            # Manual implementations
            df['SMA_10'] = df['Close'].rolling(window=10).mean()
            df['SMA_20'] = df['Close'].rolling(window=20).mean()
            df['SMA_50'] = df['Close'].rolling(window=50).mean()

            # Exponential Moving Average
            df['EMA_12'] = df['Close'].ewm(span=12, adjust=False).mean()
            df['EMA_26'] = df['Close'].ewm(span=26, adjust=False).mean()

            # MACD
            df['MACD'] = df['EMA_12'] - df['EMA_26']
            df['MACD_signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
            df['MACD_hist'] = df['MACD'] - df['MACD_signal']

        logger.debug("Added trend indicators")
        return df

    def _add_momentum_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add momentum indicators (RSI, Stochastic)"""

        if HAS_PANDAS_TA:
            # RSI
            df['RSI_14'] = ta.rsi(df['Close'], length=14)

            # Stochastic Oscillator
            stoch = ta.stoch(df['High'], df['Low'], df['Close'])
            if stoch is not None:
                df = pd.concat([df, stoch], axis=1)
        else:
            # RSI manual implementation
            df['RSI_14'] = self._calculate_rsi(df['Close'], period=14)

            # Stochastic Oscillator
            df['Stoch_K'] = self._calculate_stochastic(df, period=14)
            df['Stoch_D'] = df['Stoch_K'].rolling(window=3).mean()

        logger.debug("Added momentum indicators")
        return df

    def _add_volatility_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add volatility indicators (Bollinger Bands, ATR)"""

        if HAS_PANDAS_TA:
            # Bollinger Bands
            bbands = ta.bbands(df['Close'], length=20)
            if bbands is not None:
                df = pd.concat([df, bbands], axis=1)

            # Average True Range
            df['ATR_14'] = ta.atr(df['High'], df['Low'], df['Close'], length=14)
        else:
            # Bollinger Bands manual
            df['BB_middle'] = df['Close'].rolling(window=20).mean()
            bb_std = df['Close'].rolling(window=20).std()
            df['BB_upper'] = df['BB_middle'] + (bb_std * 2)
            df['BB_lower'] = df['BB_middle'] - (bb_std * 2)

            # Average True Range
            df['ATR_14'] = self._calculate_atr(df, period=14)

        logger.debug("Added volatility indicators")
        return df

    def _add_volume_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add volume-based indicators"""

        if HAS_PANDAS_TA:
            # On-Balance Volume
            df['OBV'] = ta.obv(df['Close'], df['Volume'])
        else:
            # OBV manual implementation
            df['OBV'] = (np.sign(df['Close'].diff()) * df['Volume']).fillna(0).cumsum()

        # Volume SMA (always manual, simple calculation)
        df['Volume_SMA'] = df['Volume'].rolling(window=20).mean()
        df['Volume_ratio'] = df['Volume'] / df['Volume_SMA']

        logger.debug("Added volume indicators")
        return df

    def _add_price_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add price-based derived features"""

        # Returns
        df['returns'] = df['Close'].pct_change()
        df['log_returns'] = np.log(df['Close'] / df['Close'].shift(1))

        # Price differences
        df['price_change'] = df['Close'] - df['Close'].shift(1)

        # Ranges
        df['high_low_range'] = df['High'] - df['Low']
        df['open_close_range'] = abs(df['Close'] - df['Open'])

        # Relative positions
        df['close_to_high'] = (df['High'] - df['Close']) / df['High']
        df['close_to_low'] = (df['Close'] - df['Low']) / df['Low']

        # Lag features (previous days' prices)
        for lag in [1, 2, 3, 5]:
            df[f'close_lag_{lag}'] = df['Close'].shift(lag)

        logger.debug("Added price features")
        return df

    def _add_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add time-based features with cyclical encoding"""

        # Ensure index is datetime
        if not isinstance(df.index, pd.DatetimeIndex):
            logger.warning("Index is not DatetimeIndex, skipping temporal features")
            return df

        # Day of week (cyclical encoding)
        df['day_of_week'] = df.index.dayofweek
        df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 5)
        df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 5)

        # Month (cyclical encoding)
        df['month'] = df.index.month
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

        # Quarter
        df['quarter'] = df.index.quarter

        # Special dates
        df['is_month_start'] = df.index.is_month_start.astype(int)
        df['is_month_end'] = df.index.is_month_end.astype(int)
        df['is_quarter_end'] = df.index.is_quarter_end.astype(int)

        # Drop original non-cyclical features
        df = df.drop(['day_of_week', 'month'], axis=1)

        logger.debug("Added temporal features")
        return df

    # Helper methods for manual calculations

    @staticmethod
    def _calculate_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
        """Calculate RSI manually"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()

        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi

    @staticmethod
    def _calculate_stochastic(df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calculate Stochastic %K manually"""
        low_min = df['Low'].rolling(window=period).min()
        high_max = df['High'].rolling(window=period).max()

        stoch_k = 100 * (df['Close'] - low_min) / (high_max - low_min)
        return stoch_k

    @staticmethod
    def _calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calculate Average True Range manually"""
        high_low = df['High'] - df['Low']
        high_close = abs(df['High'] - df['Close'].shift())
        low_close = abs(df['Low'] - df['Close'].shift())

        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        atr = true_range.rolling(window=period).mean()

        return atr

    def get_feature_importance(self, df: pd.DataFrame, target_col: str = 'Close') -> pd.DataFrame:
        """
        Calculate feature importance using correlation with target.

        Args:
            df: DataFrame with features
            target_col: Target column name

        Returns:
            DataFrame with feature importance scores
        """
        # Calculate correlations
        correlations = df.corr()[target_col].abs().sort_values(ascending=False)

        # Remove target itself
        correlations = correlations.drop(target_col)

        importance_df = pd.DataFrame({
            'feature': correlations.index,
            'importance': correlations.values
        })

        return importance_df

    def select_top_features(
        self,
        df: pd.DataFrame,
        n_features: int = 20,
        target_col: str = 'Close'
    ) -> pd.DataFrame:
        """
        Select top N most important features.

        Args:
            df: DataFrame with features
            n_features: Number of features to select
            target_col: Target column name

        Returns:
            DataFrame with selected features
        """
        importance = self.get_feature_importance(df, target_col)
        top_features = importance.head(n_features)['feature'].tolist()

        # Always include target
        if target_col not in top_features:
            top_features.append(target_col)

        selected_df = df[top_features]
        logger.info(f"Selected top {n_features} features")

        return selected_df


# Example usage
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Create sample OHLCV data
    dates = pd.date_range('2020-01-01', periods=500, freq='D')
    np.random.seed(42)

    df = pd.DataFrame({
        'Open': 100 + np.random.randn(500).cumsum(),
        'High': 102 + np.random.randn(500).cumsum(),
        'Low': 98 + np.random.randn(500).cumsum(),
        'Close': 100 + np.random.randn(500).cumsum(),
        'Volume': np.random.randint(1000000, 10000000, 500)
    }, index=dates)

    # Ensure High >= Low
    df['High'] = df[['High', 'Low', 'Close']].max(axis=1)
    df['Low'] = df[['High', 'Low', 'Close']].min(axis=1)

    print("Original data shape:", df.shape)
    print(df.head())

    # Create features
    engineer = FeatureEngineer()
    df_features = engineer.create_features(df)

    print(f"\nData with features shape: {df_features.shape}")
    print(f"Number of features created: {df_features.shape[1] - 5}")  # Subtract original OHLCV
    print("\nFeature columns:")
    print(df_features.columns.tolist())

    # Feature importance
    print("\nTop 10 features by importance:")
    importance = engineer.get_feature_importance(df_features)
    print(importance.head(10))
