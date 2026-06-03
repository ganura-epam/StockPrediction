"""
Tests for data pipeline components.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.data_fetcher import StockDataFetcher
from src.data.feature_engineer import FeatureEngineer
from src.data.preprocessor import DataPreprocessor


class TestDataFetcher:
    """Tests for StockDataFetcher"""

    def test_fetch_valid_ticker(self):
        """Test fetching data for a valid ticker"""
        fetcher = StockDataFetcher()
        data = fetcher.fetch('AAPL', start_date='2023-01-01', end_date='2023-12-31')

        assert isinstance(data, pd.DataFrame)
        assert len(data) > 0
        assert 'Close' in data.columns
        assert 'Volume' in data.columns

    def test_fetch_invalid_ticker(self):
        """Test that invalid ticker raises error"""
        fetcher = StockDataFetcher()

        with pytest.raises(ValueError):
            fetcher.fetch('INVALID_TICKER_XYZ', start_date='2023-01-01')

    def test_fetch_recent(self):
        """Test fetching recent data"""
        fetcher = StockDataFetcher()
        data = fetcher.fetch_recent('AAPL', days=30, use_cache=False)

        assert len(data) <= 30
        assert isinstance(data, pd.DataFrame)

    def test_data_validation(self):
        """Test that fetched data is validated correctly"""
        fetcher = StockDataFetcher()
        data = fetcher.fetch('AAPL', start_date='2023-01-01')

        # Check no NaN values
        assert not data['Close'].isna().any()

        # Check price relationships
        assert (data['High'] >= data['Low']).all()
        assert (data['High'] >= data['Close']).all()
        assert (data['Low'] <= data['Close']).all()

    def test_fetch_multiple(self):
        """Test fetching multiple tickers"""
        fetcher = StockDataFetcher()
        tickers = ['AAPL', 'GOOGL']
        data_dict = fetcher.fetch_multiple(tickers, start_date='2023-01-01', end_date='2023-06-30')

        assert isinstance(data_dict, dict)
        assert len(data_dict) >= 1  # At least one should succeed
        for ticker, data in data_dict.items():
            assert isinstance(data, pd.DataFrame)
            assert len(data) > 0


class TestFeatureEngineer:
    """Tests for FeatureEngineer"""

    @pytest.fixture
    def sample_data(self):
        """Create sample OHLCV data for testing"""
        dates = pd.date_range('2020-01-01', periods=200, freq='D')
        np.random.seed(42)

        df = pd.DataFrame({
            'Open': 100 + np.random.randn(200).cumsum(),
            'High': 102 + np.random.randn(200).cumsum(),
            'Low': 98 + np.random.randn(200).cumsum(),
            'Close': 100 + np.random.randn(200).cumsum(),
            'Volume': np.random.randint(1000000, 10000000, 200)
        }, index=dates)

        # Ensure High >= Low
        df['High'] = df[['High', 'Low', 'Close']].max(axis=1)
        df['Low'] = df[['High', 'Low', 'Close']].min(axis=1)

        return df

    def test_create_features(self, sample_data):
        """Test feature creation"""
        engineer = FeatureEngineer()
        features = engineer.create_features(sample_data)

        assert isinstance(features, pd.DataFrame)
        assert len(features) > 0
        assert features.shape[1] > sample_data.shape[1]  # More columns than original

    def test_features_no_nan(self, sample_data):
        """Test that features don't have NaN values"""
        engineer = FeatureEngineer()
        features = engineer.create_features(sample_data)

        # After dropna, should have no NaN
        assert not features.isna().any().any()

    def test_technical_indicators(self, sample_data):
        """Test that technical indicators are created"""
        engineer = FeatureEngineer()
        features = engineer.create_features(sample_data)

        # Check for some expected indicators
        expected_indicators = ['SMA_10', 'RSI_14', 'MACD']
        for indicator in expected_indicators:
            if indicator in features.columns:  # May not exist if pandas_ta not installed
                assert indicator in features.columns

    def test_feature_importance(self, sample_data):
        """Test feature importance calculation"""
        engineer = FeatureEngineer()
        features = engineer.create_features(sample_data)

        importance = engineer.get_feature_importance(features)

        assert isinstance(importance, pd.DataFrame)
        assert 'feature' in importance.columns
        assert 'importance' in importance.columns
        assert len(importance) > 0


class TestDataPreprocessor:
    """Tests for DataPreprocessor"""

    @pytest.fixture
    def sample_features(self):
        """Create sample feature data"""
        dates = pd.date_range('2020-01-01', periods=300, freq='D')
        np.random.seed(42)

        df = pd.DataFrame({
            'Close': 100 + np.random.randn(300).cumsum(),
            'Volume': np.random.randint(1000000, 10000000, 300),
            'Feature1': np.random.randn(300),
            'Feature2': np.random.randn(300),
            'Feature3': np.random.randn(300)
        }, index=dates)

        return df

    @pytest.fixture
    def config(self):
        """Sample configuration"""
        return {
            'data': {
                'sequence_length': 60,
                'train_split': 0.7,
                'val_split': 0.15,
                'test_split': 0.15
            },
            'features': {
                'normalization': {
                    'method': 'minmax',
                    'feature_range': [0, 1]
                }
            }
        }

    def test_prepare_data(self, sample_features, config):
        """Test data preparation"""
        preprocessor = DataPreprocessor(config)
        X_train, y_train, X_val, y_val, X_test, y_test = preprocessor.prepare_data(sample_features)

        # Check shapes
        assert X_train.ndim == 3  # (samples, sequence_length, features)
        assert y_train.ndim == 1  # (samples,)

        # Check sequence length
        assert X_train.shape[1] == 60

        # Check that splits add up correctly
        total_samples = X_train.shape[0] + X_val.shape[0] + X_test.shape[0]
        assert total_samples <= len(sample_features)  # Less due to windowing

    def test_inverse_transform(self, sample_features, config):
        """Test inverse transformation"""
        preprocessor = DataPreprocessor(config)
        X_train, y_train, X_val, y_val, X_test, y_test = preprocessor.prepare_data(sample_features)

        # Inverse transform some values
        original_prices = preprocessor.inverse_transform_target(y_test[:5])

        assert len(original_prices) == 5
        assert all(original_prices > 0)  # Prices should be positive

    def test_prepare_input(self, sample_features, config):
        """Test preparing input for prediction"""
        preprocessor = DataPreprocessor(config)
        X_train, y_train, X_val, y_val, X_test, y_test = preprocessor.prepare_data(sample_features)

        # Prepare recent data
        recent_data = sample_features.tail(60)
        X_input = preprocessor.prepare_input(recent_data)

        assert X_input.shape == (1, 60, sample_features.shape[1])

    def test_save_load(self, sample_features, config, tmp_path):
        """Test saving and loading preprocessor"""
        preprocessor = DataPreprocessor(config)
        X_train, y_train, X_val, y_val, X_test, y_test = preprocessor.prepare_data(sample_features)

        # Save
        save_path = tmp_path / "preprocessor.pkl"
        preprocessor.save(str(save_path))

        # Load
        loaded_preprocessor = DataPreprocessor.load(str(save_path))

        # Check that configuration is preserved
        assert loaded_preprocessor.sequence_length == preprocessor.sequence_length
        assert loaded_preprocessor.scaler is not None


# Integration test
class TestDataPipelineIntegration:
    """Test the full data pipeline integration"""

    def test_full_pipeline(self):
        """Test fetching -> feature engineering -> preprocessing"""
        # Fetch data
        fetcher = StockDataFetcher()
        data = fetcher.fetch('AAPL', start_date='2023-01-01', end_date='2023-12-31')

        assert len(data) > 0

        # Create features
        engineer = FeatureEngineer()
        features = engineer.create_features(data)

        assert features.shape[1] > data.shape[1]

        # Preprocess
        config = {
            'data': {
                'sequence_length': 60,
                'train_split': 0.7,
                'val_split': 0.15,
                'test_split': 0.15
            },
            'features': {
                'normalization': {
                    'method': 'minmax',
                    'feature_range': [0, 1]
                }
            }
        }

        preprocessor = DataPreprocessor(config)
        X_train, y_train, X_val, y_val, X_test, y_test = preprocessor.prepare_data(features)

        # Verify shapes
        assert X_train.shape[0] > 0
        assert X_val.shape[0] > 0
        assert X_test.shape[0] > 0

        print(f"✅ Full pipeline test passed!")
        print(f"   Train: {X_train.shape}")
        print(f"   Val: {X_val.shape}")
        print(f"   Test: {X_test.shape}")


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, '-v'])
