"""
Training Pipeline for LSTM Stock Prediction Model

This module provides a comprehensive training pipeline with callbacks,
logging, and visualization capabilities.
"""

import logging
import os
from typing import Optional, Dict, Tuple, List
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import callbacks

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    Training pipeline with advanced callbacks and monitoring.

    Features:
        - Early stopping to prevent overfitting
        - Model checkpointing to save best model
        - Learning rate reduction on plateau
        - TensorBoard logging for monitoring
        - Training history visualization
    """

    def __init__(
        self,
        model: keras.Model,
        checkpoint_dir: str = "checkpoints",
        log_dir: str = "logs",
        early_stopping_patience: int = 10,
        reduce_lr_patience: int = 5,
        min_delta: float = 0.0001,
        reduce_lr_factor: float = 0.5,
        min_lr: float = 1e-7
    ):
        """
        Initialize the trainer.

        Args:
            model: Compiled Keras model to train
            checkpoint_dir: Directory to save model checkpoints
            log_dir: Directory for TensorBoard logs
            early_stopping_patience: Epochs to wait before early stopping
            reduce_lr_patience: Epochs to wait before reducing learning rate
            min_delta: Minimum change to qualify as improvement
            reduce_lr_factor: Factor to reduce learning rate
            min_lr: Minimum learning rate

        Raises:
            ValueError: If parameters are invalid
        """
        self._validate_inputs(
            early_stopping_patience,
            reduce_lr_patience,
            min_delta,
            reduce_lr_factor,
            min_lr
        )

        self.model = model
        self.checkpoint_dir = checkpoint_dir
        self.log_dir = log_dir
        self.early_stopping_patience = early_stopping_patience
        self.reduce_lr_patience = reduce_lr_patience
        self.min_delta = min_delta
        self.reduce_lr_factor = reduce_lr_factor
        self.min_lr = min_lr
        self.history = None

        # Create directories
        os.makedirs(checkpoint_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)

        logger.info("ModelTrainer initialized successfully")

    def _validate_inputs(
        self,
        early_stopping_patience: int,
        reduce_lr_patience: int,
        min_delta: float,
        reduce_lr_factor: float,
        min_lr: float
    ) -> None:
        """
        Validate initialization parameters.

        Args:
            early_stopping_patience: Early stopping patience
            reduce_lr_patience: LR reduction patience
            min_delta: Minimum delta
            reduce_lr_factor: LR reduction factor
            min_lr: Minimum learning rate

        Raises:
            ValueError: If parameters are invalid
        """
        if early_stopping_patience <= 0:
            raise ValueError(f"early_stopping_patience must be positive, got {early_stopping_patience}")

        if reduce_lr_patience <= 0:
            raise ValueError(f"reduce_lr_patience must be positive, got {reduce_lr_patience}")

        if min_delta < 0:
            raise ValueError(f"min_delta must be non-negative, got {min_delta}")

        if not 0 < reduce_lr_factor < 1:
            raise ValueError(f"reduce_lr_factor must be in (0, 1), got {reduce_lr_factor}")

        if min_lr <= 0:
            raise ValueError(f"min_lr must be positive, got {min_lr}")

    def _create_callbacks(
        self,
        checkpoint_path: str,
        tensorboard_path: str,
        monitor: str = "val_loss",
        mode: str = "min"
    ) -> List[callbacks.Callback]:
        """
        Create training callbacks.

        Args:
            checkpoint_path: Path to save model checkpoints
            tensorboard_path: Path for TensorBoard logs
            monitor: Metric to monitor
            mode: 'min' or 'max' for monitoring

        Returns:
            List of Keras callbacks
        """
        callback_list = []

        # Early Stopping
        early_stopping = callbacks.EarlyStopping(
            monitor=monitor,
            patience=self.early_stopping_patience,
            min_delta=self.min_delta,
            mode=mode,
            verbose=1,
            restore_best_weights=True
        )
        callback_list.append(early_stopping)
        logger.info(f"Early stopping: patience={self.early_stopping_patience}, min_delta={self.min_delta}")

        # Model Checkpoint
        model_checkpoint = callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor=monitor,
            mode=mode,
            save_best_only=True,
            save_weights_only=False,
            verbose=1
        )
        callback_list.append(model_checkpoint)
        logger.info(f"Model checkpoint: {checkpoint_path}")

        # Reduce Learning Rate on Plateau
        reduce_lr = callbacks.ReduceLROnPlateau(
            monitor=monitor,
            factor=self.reduce_lr_factor,
            patience=self.reduce_lr_patience,
            min_delta=self.min_delta,
            mode=mode,
            verbose=1,
            min_lr=self.min_lr
        )
        callback_list.append(reduce_lr)
        logger.info(
            f"ReduceLROnPlateau: patience={self.reduce_lr_patience}, "
            f"factor={self.reduce_lr_factor}, min_lr={self.min_lr}"
        )

        # TensorBoard
        tensorboard = callbacks.TensorBoard(
            log_dir=tensorboard_path,
            histogram_freq=1,
            write_graph=True,
            write_images=False,
            update_freq="epoch",
            profile_batch=0
        )
        callback_list.append(tensorboard)
        logger.info(f"TensorBoard logging: {tensorboard_path}")

        return callback_list

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 100,
        batch_size: int = 32,
        validation_split: float = 0.2,
        shuffle: bool = True,
        verbose: int = 1
    ) -> keras.callbacks.History:
        """
        Train the model with callbacks and monitoring.

        Args:
            X_train: Training features
            y_train: Training targets
            X_val: Validation features (optional)
            y_val: Validation targets (optional)
            epochs: Number of training epochs
            batch_size: Batch size for training
            validation_split: Fraction of training data for validation (if X_val not provided)
            shuffle: Whether to shuffle training data
            verbose: Verbosity mode (0, 1, or 2)

        Returns:
            Training history object

        Raises:
            ValueError: If input data is invalid
        """
        # Validate inputs
        if len(X_train) != len(y_train):
            raise ValueError(
                f"X_train and y_train must have same length: {len(X_train)} vs {len(y_train)}"
            )

        if X_val is not None and y_val is not None:
            if len(X_val) != len(y_val):
                raise ValueError(
                    f"X_val and y_val must have same length: {len(X_val)} vs {len(y_val)}"
                )
            validation_data = (X_val, y_val)
            validation_split = 0.0
        else:
            validation_data = None

        if epochs <= 0:
            raise ValueError(f"epochs must be positive, got {epochs}")

        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        # Create timestamped paths
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        checkpoint_path = os.path.join(
            self.checkpoint_dir,
            f"model_checkpoint_{timestamp}.keras"
        )
        tensorboard_path = os.path.join(self.log_dir, timestamp)

        # Create callbacks
        callback_list = self._create_callbacks(checkpoint_path, tensorboard_path)

        # Log training configuration
        logger.info("="*60)
        logger.info("Training Configuration")
        logger.info("="*60)
        logger.info(f"Training samples: {len(X_train)}")
        logger.info(f"Validation samples: {len(X_val) if X_val is not None else 'N/A'}")
        logger.info(f"Epochs: {epochs}")
        logger.info(f"Batch size: {batch_size}")
        logger.info(f"Validation split: {validation_split if validation_data is None else 0.0}")
        logger.info("="*60)

        try:
            # Train the model
            self.history = self.model.fit(
                X_train,
                y_train,
                validation_data=validation_data,
                validation_split=validation_split,
                epochs=epochs,
                batch_size=batch_size,
                callbacks=callback_list,
                shuffle=shuffle,
                verbose=verbose
            )

            logger.info("Training completed successfully")
            logger.info(f"Best model saved at: {checkpoint_path}")

            return self.history

        except Exception as e:
            logger.error(f"Error during training: {str(e)}")
            raise

    def plot_history(
        self,
        metrics: Optional[List[str]] = None,
        save_path: Optional[str] = None,
        figsize: Tuple[int, int] = (15, 5)
    ) -> None:
        """
        Plot training history.

        Args:
            metrics: List of metrics to plot (default: ['loss', 'mae'])
            save_path: Path to save the plot (optional)
            figsize: Figure size as (width, height)

        Raises:
            ValueError: If training history not available
        """
        if self.history is None:
            raise ValueError("No training history available. Train the model first.")

        if metrics is None:
            metrics = ['loss', 'mae']

        available_metrics = list(self.history.history.keys())
        available_metrics = [m for m in available_metrics if not m.startswith('val_')]

        # Filter requested metrics to those available
        metrics = [m for m in metrics if m in available_metrics]

        if not metrics:
            logger.warning("No valid metrics found in history")
            return

        n_metrics = len(metrics)
        fig, axes = plt.subplots(1, n_metrics, figsize=figsize)

        if n_metrics == 1:
            axes = [axes]

        for idx, metric in enumerate(metrics):
            ax = axes[idx]

            # Plot training metric
            epochs = range(1, len(self.history.history[metric]) + 1)
            ax.plot(epochs, self.history.history[metric], 'b-', label=f'Training {metric}')

            # Plot validation metric if available
            val_metric = f'val_{metric}'
            if val_metric in self.history.history:
                ax.plot(
                    epochs,
                    self.history.history[val_metric],
                    'r-',
                    label=f'Validation {metric}'
                )

            ax.set_title(f'{metric.upper()} over Epochs', fontsize=12, fontweight='bold')
            ax.set_xlabel('Epoch', fontsize=10)
            ax.set_ylabel(metric.upper(), fontsize=10)
            ax.legend(loc='best')
            ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            try:
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"Training history plot saved to {save_path}")
            except Exception as e:
                logger.error(f"Error saving plot: {str(e)}")

        plt.show()

    def get_history_dict(self) -> Dict:
        """
        Get training history as dictionary.

        Returns:
            Dictionary containing training history

        Raises:
            ValueError: If training history not available
        """
        if self.history is None:
            raise ValueError("No training history available. Train the model first.")

        return self.history.history

    def get_best_epoch(self, metric: str = "val_loss", mode: str = "min") -> Tuple[int, float]:
        """
        Get the epoch with best metric value.

        Args:
            metric: Metric to evaluate
            mode: 'min' or 'max'

        Returns:
            Tuple of (best_epoch, best_value)

        Raises:
            ValueError: If training history not available or metric not found
        """
        if self.history is None:
            raise ValueError("No training history available. Train the model first.")

        if metric not in self.history.history:
            raise ValueError(f"Metric '{metric}' not found in history")

        values = self.history.history[metric]

        if mode == "min":
            best_idx = np.argmin(values)
        elif mode == "max":
            best_idx = np.argmax(values)
        else:
            raise ValueError(f"mode must be 'min' or 'max', got {mode}")

        best_epoch = best_idx + 1
        best_value = values[best_idx]

        return best_epoch, best_value

    def __repr__(self) -> str:
        """String representation of the trainer."""
        return (
            f"ModelTrainer(checkpoint_dir='{self.checkpoint_dir}', "
            f"log_dir='{self.log_dir}', "
            f"early_stopping_patience={self.early_stopping_patience}, "
            f"reduce_lr_patience={self.reduce_lr_patience})"
        )
