"""
LSTM Model Architecture for Stock Price Prediction

This module provides a configurable LSTM model with dropout regularization,
save/load functionality, and proper error handling.
"""

import logging
import os
from typing import Tuple, Optional, List
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, optimizers

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LSTMModel:
    """
    LSTM-based model for time series prediction.

    Attributes:
        input_shape: Tuple of (sequence_length, n_features)
        lstm_units: List of LSTM layer units [128, 64, 32]
        dropout_rate: Dropout rate for regularization
        learning_rate: Learning rate for Adam optimizer
        model: Compiled Keras model
    """

    def __init__(
        self,
        input_shape: Tuple[int, int],
        lstm_units: Optional[List[int]] = None,
        dropout_rate: float = 0.2,
        learning_rate: float = 0.001,
        output_dim: int = 1
    ):
        """
        Initialize LSTM model.

        Args:
            input_shape: Tuple of (sequence_length, n_features)
            lstm_units: List of units for each LSTM layer (default: [128, 64, 32])
            dropout_rate: Dropout rate for regularization (default: 0.2)
            learning_rate: Learning rate for optimizer (default: 0.001)
            output_dim: Output dimension (default: 1 for single-step prediction)

        Raises:
            ValueError: If input parameters are invalid
        """
        if lstm_units is None:
            lstm_units = [128, 64, 32]

        self._validate_inputs(input_shape, lstm_units, dropout_rate, learning_rate)

        self.input_shape = input_shape
        self.lstm_units = lstm_units
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.output_dim = output_dim
        self.model = None

        self._build_model()
        logger.info("LSTM model initialized successfully")

    def _validate_inputs(
        self,
        input_shape: Tuple[int, int],
        lstm_units: List[int],
        dropout_rate: float,
        learning_rate: float
    ) -> None:
        """
        Validate input parameters.

        Args:
            input_shape: Input shape tuple
            lstm_units: List of LSTM units
            dropout_rate: Dropout rate
            learning_rate: Learning rate

        Raises:
            ValueError: If any parameter is invalid
        """
        if len(input_shape) != 2:
            raise ValueError(f"input_shape must be a tuple of length 2, got {len(input_shape)}")

        if input_shape[0] <= 0 or input_shape[1] <= 0:
            raise ValueError(f"input_shape dimensions must be positive, got {input_shape}")

        if not lstm_units or len(lstm_units) == 0:
            raise ValueError("lstm_units must contain at least one layer")

        if any(units <= 0 for units in lstm_units):
            raise ValueError(f"All LSTM units must be positive, got {lstm_units}")

        if not 0 <= dropout_rate < 1:
            raise ValueError(f"dropout_rate must be in [0, 1), got {dropout_rate}")

        if learning_rate <= 0:
            raise ValueError(f"learning_rate must be positive, got {learning_rate}")

    def _build_model(self) -> None:
        """
        Build the LSTM model architecture.

        Architecture:
            - Multiple LSTM layers with decreasing units
            - Dropout after each LSTM layer for regularization
            - Dense output layer
        """
        try:
            model = models.Sequential(name="LSTM_Stock_Predictor")

            # First LSTM layer
            model.add(layers.Input(shape=self.input_shape))
            model.add(layers.LSTM(
                units=self.lstm_units[0],
                return_sequences=len(self.lstm_units) > 1,
                name=f"lstm_1"
            ))
            model.add(layers.Dropout(self.dropout_rate, name=f"dropout_1"))

            # Hidden LSTM layers
            for i, units in enumerate(self.lstm_units[1:], start=2):
                return_sequences = i < len(self.lstm_units)
                model.add(layers.LSTM(
                    units=units,
                    return_sequences=return_sequences,
                    name=f"lstm_{i}"
                ))
                model.add(layers.Dropout(self.dropout_rate, name=f"dropout_{i}"))

            # Output layer
            model.add(layers.Dense(self.output_dim, name="output"))

            # Compile model
            optimizer = optimizers.Adam(learning_rate=self.learning_rate)
            model.compile(
                optimizer=optimizer,
                loss="mse",
                metrics=["mae", "mape"]
            )

            self.model = model
            logger.info(f"Model built successfully with {len(self.lstm_units)} LSTM layers")

        except Exception as e:
            logger.error(f"Error building model: {str(e)}")
            raise

    def summary(self) -> None:
        """Print model architecture summary."""
        if self.model is None:
            raise ValueError("Model not built yet")
        self.model.summary()

    def get_model(self) -> keras.Model:
        """
        Get the underlying Keras model.

        Returns:
            Compiled Keras model

        Raises:
            ValueError: If model not built
        """
        if self.model is None:
            raise ValueError("Model not built yet")
        return self.model

    def save(self, filepath: str, save_format: str = "keras") -> None:
        """
        Save the model to disk.

        Args:
            filepath: Path to save the model
            save_format: Format to save ('keras' or 'h5')

        Raises:
            ValueError: If model not built or invalid format
            IOError: If save operation fails
        """
        if self.model is None:
            raise ValueError("Model not built yet")

        if save_format not in ["keras", "h5"]:
            raise ValueError(f"save_format must be 'keras' or 'h5', got {save_format}")

        try:
            # Create directory if it doesn't exist
            os.makedirs(os.path.dirname(filepath), exist_ok=True)

            # Add extension if not present
            if save_format == "keras" and not filepath.endswith(".keras"):
                filepath = filepath + ".keras"
            elif save_format == "h5" and not filepath.endswith(".h5"):
                filepath = filepath + ".h5"

            self.model.save(filepath, save_format=save_format)
            logger.info(f"Model saved successfully to {filepath}")

        except Exception as e:
            logger.error(f"Error saving model: {str(e)}")
            raise IOError(f"Failed to save model: {str(e)}")

    @classmethod
    def load(cls, filepath: str) -> 'LSTMModel':
        """
        Load a saved model from disk.

        Args:
            filepath: Path to the saved model

        Returns:
            LSTMModel instance with loaded weights

        Raises:
            FileNotFoundError: If model file doesn't exist
            IOError: If load operation fails
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")

        try:
            loaded_model = keras.models.load_model(filepath)

            # Extract configuration from loaded model
            input_shape = loaded_model.input_shape[1:]

            # Count LSTM layers and extract units
            lstm_units = []
            for layer in loaded_model.layers:
                if isinstance(layer, layers.LSTM):
                    lstm_units.append(layer.units)

            # Extract dropout rate from first dropout layer
            dropout_rate = 0.2  # Default
            for layer in loaded_model.layers:
                if isinstance(layer, layers.Dropout):
                    dropout_rate = layer.rate
                    break

            # Extract learning rate
            learning_rate = loaded_model.optimizer.learning_rate.numpy()

            # Extract output dimension
            output_dim = loaded_model.output_shape[-1]

            # Create instance
            instance = cls(
                input_shape=input_shape,
                lstm_units=lstm_units,
                dropout_rate=dropout_rate,
                learning_rate=learning_rate,
                output_dim=output_dim
            )
            instance.model = loaded_model

            logger.info(f"Model loaded successfully from {filepath}")
            return instance

        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            raise IOError(f"Failed to load model: {str(e)}")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions on input data.

        Args:
            X: Input data of shape (n_samples, sequence_length, n_features)

        Returns:
            Predictions array

        Raises:
            ValueError: If model not built or invalid input shape
        """
        if self.model is None:
            raise ValueError("Model not built yet")

        if len(X.shape) != 3:
            raise ValueError(f"Input must be 3D (samples, timesteps, features), got shape {X.shape}")

        if X.shape[1:] != self.input_shape:
            raise ValueError(
                f"Input shape {X.shape[1:]} doesn't match expected {self.input_shape}"
            )

        try:
            predictions = self.model.predict(X)
            return predictions
        except Exception as e:
            logger.error(f"Error making predictions: {str(e)}")
            raise

    def __repr__(self) -> str:
        """String representation of the model."""
        return (
            f"LSTMModel(input_shape={self.input_shape}, "
            f"lstm_units={self.lstm_units}, "
            f"dropout_rate={self.dropout_rate}, "
            f"learning_rate={self.learning_rate}, "
            f"output_dim={self.output_dim})"
        )
