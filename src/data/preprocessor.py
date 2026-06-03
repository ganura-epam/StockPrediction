"""
Data Preprocessor
Handles data cleaning, normalization, and sequence generation for LSTM.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler
from typing import Tuple, Optional
import pickle
import logging
import yaml

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """
    Preprocesses stock data for LSTM training.

    Features:
    - Multiple normalization methods (MinMax, Standard, Robust)
    - Chronological train/val/test splits
    - Sequence generation with sliding window
    - Scaler persistence for inference
    """

    def __init__(self, config: Optional[dict] = None):
        """
        Initialize the preprocessor.

        Args:
            config: Configuration dictionary (or loads from config.yaml)
        """
        if config is None:
            with open('config/config.yaml', 'r') as f:
                config = yaml.safe_load(f)

        self.config = config
        self.sequence_length = config['data']['sequence_length']
        self.train_split = config['data']['train_split']
        self.val_split = config['data']['val_split']
        self.test_split = config['data']['test_split']

        self.normalization_method = config['features']['normalization']['method']
        self.feature_range = tuple(config['features']['normalization']['feature_range'])

        self.scaler = None
        self.feature_columns = None

        logger.info(f"DataPreprocessor initialized: sequence_length={self.sequence_length}, "
                   f"normalization={self.normalization_method}")

    def prepare_data(self, df: pd.DataFrame) -> Tuple[np.ndarray, ...]:
        """
        Complete data preparation pipeline.

        Args:
            df: DataFrame with features and target

        Returns:
            Tuple of (X_train, y_train, X_val, y_val, X_test, y_test)
        """
        logger.info("Starting data preparation pipeline")

        # Store feature columns (exclude target if present)
        if 'Close' in df.columns:
            self.feature_columns = df.columns.tolist()
            target_col = 'Close'
        else:
            raise ValueError("DataFrame must contain 'Close' column as target")

        # Ensure chronological order
        df = df.sort_index()

        # Split data chronologically
        train_df, val_df, test_df = self._train_val_test_split(df)
        logger.info(f"Split sizes: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")

        # Fit scaler on training data only
        train_scaled = self._fit_transform(train_df)
        val_scaled = self._transform(val_df)
        test_scaled = self._transform(test_df)

        # Create sequences
        X_train, y_train = self._create_sequences(train_scaled, target_col_idx=self.feature_columns.index(target_col))
        X_val, y_val = self._create_sequences(val_scaled, target_col_idx=self.feature_columns.index(target_col))
        X_test, y_test = self._create_sequences(test_scaled, target_col_idx=self.feature_columns.index(target_col))

        logger.info(f"Sequence generation complete:")
        logger.info(f"  X_train: {X_train.shape}, y_train: {y_train.shape}")
        logger.info(f"  X_val: {X_val.shape}, y_val: {y_val.shape}")
        logger.info(f"  X_test: {X_test.shape}, y_test: {y_test.shape}")

        return X_train, y_train, X_val, y_val, X_test, y_test

    def _train_val_test_split(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, ...]:
        """
        Split data into train, validation, and test sets chronologically.

        Args:
            df: Input DataFrame

        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        n = len(df)
        train_end = int(n * self.train_split)
        val_end = train_end + int(n * self.val_split)

        train_df = df.iloc[:train_end]
        val_df = df.iloc[train_end:val_end]
        test_df = df.iloc[val_end:]

        # Validate splits
        if len(train_df) < self.sequence_length:
            raise ValueError(f"Training set too small. Need at least {self.sequence_length} samples.")

        return train_df, val_df, test_df

    def _fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        """
        Fit scaler on data and transform.

        Args:
            df: DataFrame to fit and transform

        Returns:
            Scaled numpy array
        """
        # Initialize scaler based on config
        if self.normalization_method == 'minmax':
            self.scaler = MinMaxScaler(feature_range=self.feature_range)
        elif self.normalization_method == 'standard':
            self.scaler = StandardScaler()
        elif self.normalization_method == 'robust':
            self.scaler = RobustScaler()
        else:
            raise ValueError(f"Unknown normalization method: {self.normalization_method}")

        # Fit and transform
        scaled = self.scaler.fit_transform(df.values)
        logger.info(f"Fitted {self.normalization_method} scaler on training data")

        return scaled

    def _transform(self, df: pd.DataFrame) -> np.ndarray:
        """
        Transform data using fitted scaler.

        Args:
            df: DataFrame to transform

        Returns:
            Scaled numpy array
        """
        if self.scaler is None:
            raise RuntimeError("Scaler not fitted. Call fit_transform first.")

        return self.scaler.transform(df.values)

    def _create_sequences(
        self,
        data: np.ndarray,
        target_col_idx: int = -1
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sequences for LSTM using sliding window.

        Args:
            data: Scaled data array
            target_col_idx: Index of target column (default: last column)

        Returns:
            Tuple of (X, y) where X shape is (samples, sequence_length, features)
        """
        X, y = [], []

        for i in range(self.sequence_length, len(data)):
            # X: previous sequence_length days of all features
            X.append(data[i - self.sequence_length:i])

            # y: next day's closing price (target)
            y.append(data[i, target_col_idx])

        X = np.array(X)
        y = np.array(y)

        return X, y

    def inverse_transform_target(self, scaled_values: np.ndarray) -> np.ndarray:
        """
        Inverse transform target values (closing prices) back to original scale.

        Args:
            scaled_values: Scaled target values

        Returns:
            Original scale values
        """
        if self.scaler is None:
            raise RuntimeError("Scaler not fitted.")

        # Get target column index (Close)
        target_idx = self.feature_columns.index('Close')

        # Create dummy array with same shape as training data
        n_features = len(self.feature_columns)
        dummy = np.zeros((len(scaled_values), n_features))
        dummy[:, target_idx] = scaled_values.flatten()

        # Inverse transform
        unscaled = self.scaler.inverse_transform(dummy)

        return unscaled[:, target_idx]

    def prepare_input(self, recent_data: pd.DataFrame) -> np.ndarray:
        """
        Prepare recent data for prediction (used during inference).

        Args:
            recent_data: DataFrame with recent stock data (at least sequence_length days)

        Returns:
            Scaled sequence ready for model input (1, sequence_length, features)
        """
        if len(recent_data) < self.sequence_length:
            raise ValueError(f"Need at least {self.sequence_length} days of data. Got {len(recent_data)}")

        # Take last sequence_length days
        recent_data = recent_data.tail(self.sequence_length)

        # Transform using fitted scaler
        if self.scaler is None:
            raise RuntimeError("Scaler not fitted. Load a trained preprocessor first.")

        scaled = self.scaler.transform(recent_data.values)

        # Reshape to (1, sequence_length, features)
        X = scaled.reshape(1, self.sequence_length, -1)

        return X

    def save(self, filepath: str):
        """
        Save preprocessor state (scaler and metadata).

        Args:
            filepath: Path to save preprocessor
        """
        state = {
            'scaler': self.scaler,
            'feature_columns': self.feature_columns,
            'sequence_length': self.sequence_length,
            'normalization_method': self.normalization_method,
            'config': self.config
        }

        with open(filepath, 'wb') as f:
            pickle.dump(state, f)

        logger.info(f"Preprocessor saved to {filepath}")

    @classmethod
    def load(cls, filepath: str) -> 'DataPreprocessor':
        """
        Load preprocessor from file.

        Args:
            filepath: Path to saved preprocessor

        Returns:
            Loaded DataPreprocessor instance
        """
        with open(filepath, 'rb') as f:
            state = pickle.load(f)

        # Create new instance
        preprocessor = cls(config=state['config'])
        preprocessor.scaler = state['scaler']
        preprocessor.feature_columns = state['feature_columns']
        preprocessor.sequence_length = state['sequence_length']
        preprocessor.normalization_method = state['normalization_method']

        logger.info(f"Preprocessor loaded from {filepath}")
        return preprocessor

    def get_feature_statistics(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Get statistical summary of features.

        Args:
            df: DataFrame with features

        Returns:
            DataFrame with statistics (mean, std, min, max, etc.)
        """
        stats = df.describe()
        return stats


# Example usage
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Create sample data
    dates = pd.date_range('2020-01-01', periods=1000, freq='D')
    df = pd.DataFrame({
        'Close': np.random.randn(1000).cumsum() + 100,
        'Volume': np.random.randint(1000000, 10000000, 1000),
        'Feature1': np.random.randn(1000),
        'Feature2': np.random.randn(1000)
    }, index=dates)

    print("Sample data shape:", df.shape)

    # Initialize preprocessor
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

    # Prepare data
    X_train, y_train, X_val, y_val, X_test, y_test = preprocessor.prepare_data(df)

    print(f"\nTrain shapes: X={X_train.shape}, y={y_train.shape}")
    print(f"Val shapes: X={X_val.shape}, y={y_val.shape}")
    print(f"Test shapes: X={X_test.shape}, y={y_test.shape}")

    # Test inverse transform
    original_prices = preprocessor.inverse_transform_target(y_test[:5])
    print(f"\nInverse transformed prices: {original_prices}")

    # Save and load
    preprocessor.save('test_preprocessor.pkl')
    loaded_prep = DataPreprocessor.load('test_preprocessor.pkl')
    print("\nPreprocessor saved and loaded successfully!")
