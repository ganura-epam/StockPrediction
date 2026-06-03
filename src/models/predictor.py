"""
Prediction Module with Confidence Intervals

This module provides prediction capabilities with uncertainty estimation
using Monte Carlo Dropout and inverse scaling.
"""

import logging
import os
import pickle
from typing import Optional, Tuple, Dict, Any
import numpy as np
import tensorflow as tf
from tensorflow import keras

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class StockPredictor:
    """
    Predictor with Monte Carlo Dropout for uncertainty estimation.

    Features:
        - Monte Carlo Dropout for confidence intervals
        - Batch prediction for efficiency
        - Inverse transformation to original scale
        - Save/load trained predictor with scaler
    """

    def __init__(
        self,
        model: keras.Model,
        scaler: Optional[Any] = None,
        feature_scaler: Optional[Any] = None,
        mc_iterations: int = 100
    ):
        """
        Initialize the predictor.

        Args:
            model: Trained Keras model
            scaler: Scaler for target variable (e.g., MinMaxScaler)
            feature_scaler: Scaler for features (optional)
            mc_iterations: Number of Monte Carlo iterations for uncertainty estimation

        Raises:
            ValueError: If parameters are invalid
        """
        if mc_iterations <= 0:
            raise ValueError(f"mc_iterations must be positive, got {mc_iterations}")

        self.model = model
        self.scaler = scaler
        self.feature_scaler = feature_scaler
        self.mc_iterations = mc_iterations

        logger.info(f"StockPredictor initialized with {mc_iterations} MC iterations")

    def predict(
        self,
        X: np.ndarray,
        inverse_transform: bool = True,
        return_confidence: bool = False,
        confidence_level: float = 0.95
    ) -> np.ndarray:
        """
        Make predictions on input data.

        Args:
            X: Input data of shape (n_samples, sequence_length, n_features)
            inverse_transform: Whether to inverse transform predictions
            return_confidence: Whether to return confidence intervals
            confidence_level: Confidence level for intervals (default: 0.95)

        Returns:
            Predictions array, or tuple of (predictions, lower_bound, upper_bound)
            if return_confidence is True

        Raises:
            ValueError: If input shape is invalid or confidence level out of range
        """
        if len(X.shape) != 3:
            raise ValueError(f"Input must be 3D (samples, timesteps, features), got shape {X.shape}")

        if not 0 < confidence_level < 1:
            raise ValueError(f"confidence_level must be in (0, 1), got {confidence_level}")

        try:
            # Make predictions
            predictions = self.model.predict(X, verbose=0)

            # Inverse transform if requested
            if inverse_transform and self.scaler is not None:
                predictions = self._inverse_transform(predictions)

            # Return without confidence intervals
            if not return_confidence:
                return predictions

            # Calculate confidence intervals using Monte Carlo Dropout
            lower_bound, upper_bound = self._calculate_confidence_intervals(
                X, predictions, confidence_level, inverse_transform
            )

            return predictions, lower_bound, upper_bound

        except Exception as e:
            logger.error(f"Error making predictions: {str(e)}")
            raise

    def predict_with_uncertainty(
        self,
        X: np.ndarray,
        inverse_transform: bool = True,
        confidence_level: float = 0.95
    ) -> Dict[str, np.ndarray]:
        """
        Make predictions with full uncertainty quantification.

        Args:
            X: Input data of shape (n_samples, sequence_length, n_features)
            inverse_transform: Whether to inverse transform predictions
            confidence_level: Confidence level for intervals

        Returns:
            Dictionary containing:
                - 'predictions': Mean predictions
                - 'std': Standard deviation
                - 'lower_bound': Lower confidence bound
                - 'upper_bound': Upper confidence bound

        Raises:
            ValueError: If input shape is invalid
        """
        if len(X.shape) != 3:
            raise ValueError(f"Input must be 3D (samples, timesteps, features), got shape {X.shape}")

        try:
            logger.info("Performing Monte Carlo Dropout predictions...")

            # Enable dropout during prediction
            mc_predictions = self._mc_predict(X, inverse_transform)

            # Calculate statistics
            mean_predictions = np.mean(mc_predictions, axis=0)
            std_predictions = np.std(mc_predictions, axis=0)

            # Calculate confidence intervals
            alpha = 1 - confidence_level
            lower_percentile = (alpha / 2) * 100
            upper_percentile = (1 - alpha / 2) * 100

            lower_bound = np.percentile(mc_predictions, lower_percentile, axis=0)
            upper_bound = np.percentile(mc_predictions, upper_percentile, axis=0)

            result = {
                'predictions': mean_predictions,
                'std': std_predictions,
                'lower_bound': lower_bound,
                'upper_bound': upper_bound
            }

            logger.info("Uncertainty estimation completed")
            return result

        except Exception as e:
            logger.error(f"Error in uncertainty estimation: {str(e)}")
            raise

    def _mc_predict(self, X: np.ndarray, inverse_transform: bool) -> np.ndarray:
        """
        Perform Monte Carlo Dropout predictions.

        Args:
            X: Input data
            inverse_transform: Whether to inverse transform

        Returns:
            Array of predictions from multiple forward passes
        """
        predictions = []

        for i in range(self.mc_iterations):
            # Predict with dropout enabled
            pred = self.model(X, training=True).numpy()

            # Inverse transform if requested
            if inverse_transform and self.scaler is not None:
                pred = self._inverse_transform(pred)

            predictions.append(pred)

            if (i + 1) % 20 == 0:
                logger.info(f"MC iteration {i + 1}/{self.mc_iterations} completed")

        return np.array(predictions)

    def _calculate_confidence_intervals(
        self,
        X: np.ndarray,
        predictions: np.ndarray,
        confidence_level: float,
        inverse_transform: bool
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate confidence intervals using Monte Carlo Dropout.

        Args:
            X: Input data
            predictions: Base predictions
            confidence_level: Confidence level
            inverse_transform: Whether to inverse transform

        Returns:
            Tuple of (lower_bound, upper_bound)
        """
        mc_predictions = self._mc_predict(X, inverse_transform)

        alpha = 1 - confidence_level
        lower_percentile = (alpha / 2) * 100
        upper_percentile = (1 - alpha / 2) * 100

        lower_bound = np.percentile(mc_predictions, lower_percentile, axis=0)
        upper_bound = np.percentile(mc_predictions, upper_percentile, axis=0)

        return lower_bound, upper_bound

    def batch_predict(
        self,
        X: np.ndarray,
        batch_size: int = 32,
        inverse_transform: bool = True
    ) -> np.ndarray:
        """
        Make predictions in batches for memory efficiency.

        Args:
            X: Input data of shape (n_samples, sequence_length, n_features)
            batch_size: Batch size for prediction
            inverse_transform: Whether to inverse transform predictions

        Returns:
            Predictions array

        Raises:
            ValueError: If batch_size is invalid
        """
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        if len(X.shape) != 3:
            raise ValueError(f"Input must be 3D (samples, timesteps, features), got shape {X.shape}")

        try:
            n_samples = len(X)
            predictions = []

            logger.info(f"Making batch predictions for {n_samples} samples...")

            for i in range(0, n_samples, batch_size):
                batch = X[i:i + batch_size]
                batch_pred = self.model.predict(batch, verbose=0)
                predictions.append(batch_pred)

                if (i + batch_size) % (batch_size * 10) == 0:
                    logger.info(f"Processed {min(i + batch_size, n_samples)}/{n_samples} samples")

            predictions = np.vstack(predictions)

            # Inverse transform if requested
            if inverse_transform and self.scaler is not None:
                predictions = self._inverse_transform(predictions)

            logger.info("Batch prediction completed")
            return predictions

        except Exception as e:
            logger.error(f"Error in batch prediction: {str(e)}")
            raise

    def _inverse_transform(self, data: np.ndarray) -> np.ndarray:
        """
        Inverse transform predictions to original scale.

        Args:
            data: Scaled predictions

        Returns:
            Predictions in original scale
        """
        try:
            if self.scaler is None:
                logger.warning("No scaler available, returning data as is")
                return data

            original_shape = data.shape

            # Reshape for scaler if necessary
            if len(data.shape) > 2:
                data_reshaped = data.reshape(-1, data.shape[-1])
            else:
                data_reshaped = data

            # Inverse transform
            data_original = self.scaler.inverse_transform(data_reshaped)

            # Reshape back to original
            if len(original_shape) > 2:
                data_original = data_original.reshape(original_shape)

            return data_original

        except Exception as e:
            logger.error(f"Error in inverse transform: {str(e)}")
            raise

    def save(self, filepath: str) -> None:
        """
        Save the predictor to disk.

        Args:
            filepath: Path to save the predictor (without extension)

        Raises:
            IOError: If save operation fails
        """
        try:
            # Create directory if needed
            os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)

            # Save model
            model_path = f"{filepath}_model.keras"
            self.model.save(model_path)
            logger.info(f"Model saved to {model_path}")

            # Save scalers and config
            config = {
                'scaler': self.scaler,
                'feature_scaler': self.feature_scaler,
                'mc_iterations': self.mc_iterations
            }

            config_path = f"{filepath}_config.pkl"
            with open(config_path, 'wb') as f:
                pickle.dump(config, f)
            logger.info(f"Configuration saved to {config_path}")

            logger.info(f"Predictor saved successfully to {filepath}")

        except Exception as e:
            logger.error(f"Error saving predictor: {str(e)}")
            raise IOError(f"Failed to save predictor: {str(e)}")

    @classmethod
    def load(cls, filepath: str) -> 'StockPredictor':
        """
        Load a saved predictor from disk.

        Args:
            filepath: Path to the saved predictor (without extension)

        Returns:
            StockPredictor instance

        Raises:
            FileNotFoundError: If files don't exist
            IOError: If load operation fails
        """
        model_path = f"{filepath}_model.keras"
        config_path = f"{filepath}_config.pkl"

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")

        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Configuration file not found: {config_path}")

        try:
            # Load model
            model = keras.models.load_model(model_path)
            logger.info(f"Model loaded from {model_path}")

            # Load config
            with open(config_path, 'rb') as f:
                config = pickle.load(f)
            logger.info(f"Configuration loaded from {config_path}")

            # Create instance
            instance = cls(
                model=model,
                scaler=config['scaler'],
                feature_scaler=config.get('feature_scaler'),
                mc_iterations=config['mc_iterations']
            )

            logger.info(f"Predictor loaded successfully from {filepath}")
            return instance

        except Exception as e:
            logger.error(f"Error loading predictor: {str(e)}")
            raise IOError(f"Failed to load predictor: {str(e)}")

    def __repr__(self) -> str:
        """String representation of the predictor."""
        return (
            f"StockPredictor(mc_iterations={self.mc_iterations}, "
            f"has_scaler={self.scaler is not None}, "
            f"has_feature_scaler={self.feature_scaler is not None})"
        )
