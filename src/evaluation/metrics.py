"""
Performance Metrics for Stock Prediction Models

This module provides comprehensive evaluation metrics for time series
prediction including regression metrics and directional accuracy.
"""

import logging
from typing import Dict, Optional, Tuple
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def calculate_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate Root Mean Squared Error (RMSE).

    RMSE measures the square root of the average squared differences between
    predicted and actual values. Lower values indicate better performance.

    Args:
        y_true: True values
        y_pred: Predicted values

    Returns:
        RMSE value

    Raises:
        ValueError: If arrays have different shapes or are empty
    """
    _validate_inputs(y_true, y_pred)

    try:
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        return float(rmse)
    except Exception as e:
        logger.error(f"Error calculating RMSE: {str(e)}")
        raise


def calculate_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate Mean Absolute Error (MAE).

    MAE measures the average absolute differences between predicted and
    actual values. Lower values indicate better performance.

    Args:
        y_true: True values
        y_pred: Predicted values

    Returns:
        MAE value

    Raises:
        ValueError: If arrays have different shapes or are empty
    """
    _validate_inputs(y_true, y_pred)

    try:
        mae = mean_absolute_error(y_true, y_pred)
        return float(mae)
    except Exception as e:
        logger.error(f"Error calculating MAE: {str(e)}")
        raise


def calculate_mape(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    epsilon: float = 1e-10
) -> float:
    """
    Calculate Mean Absolute Percentage Error (MAPE).

    MAPE measures the average percentage difference between predicted and
    actual values. Lower values indicate better performance.

    Args:
        y_true: True values
        y_pred: Predicted values
        epsilon: Small value to avoid division by zero

    Returns:
        MAPE value as percentage (0-100)

    Raises:
        ValueError: If arrays have different shapes or are empty
    """
    _validate_inputs(y_true, y_pred)

    try:
        # Flatten arrays
        y_true_flat = y_true.flatten()
        y_pred_flat = y_pred.flatten()

        # Add epsilon to avoid division by zero
        mape = np.mean(np.abs((y_true_flat - y_pred_flat) / (y_true_flat + epsilon))) * 100
        return float(mape)
    except Exception as e:
        logger.error(f"Error calculating MAPE: {str(e)}")
        raise


def calculate_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate R-squared (R²) score.

    R² measures the proportion of variance in the target variable that is
    predictable from the features. Values range from -inf to 1, where 1
    indicates perfect prediction.

    Args:
        y_true: True values
        y_pred: Predicted values

    Returns:
        R² score

    Raises:
        ValueError: If arrays have different shapes or are empty
    """
    _validate_inputs(y_true, y_pred)

    try:
        r2 = r2_score(y_true, y_pred)
        return float(r2)
    except Exception as e:
        logger.error(f"Error calculating R²: {str(e)}")
        raise


def calculate_directional_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lag: int = 1
) -> float:
    """
    Calculate directional accuracy.

    Directional accuracy measures how often the model correctly predicts
    the direction of price movement (up or down). This is crucial for
    trading strategies.

    Args:
        y_true: True values
        y_pred: Predicted values
        lag: Lag for calculating direction (default: 1)

    Returns:
        Directional accuracy as percentage (0-100)

    Raises:
        ValueError: If arrays have different shapes, are empty, or lag is invalid
    """
    _validate_inputs(y_true, y_pred)

    if lag <= 0:
        raise ValueError(f"lag must be positive, got {lag}")

    if len(y_true) <= lag:
        raise ValueError(f"Array length ({len(y_true)}) must be greater than lag ({lag})")

    try:
        # Flatten arrays
        y_true_flat = y_true.flatten()
        y_pred_flat = y_pred.flatten()

        # Calculate direction (1 for up, 0 for down)
        true_direction = np.diff(y_true_flat, n=lag) > 0
        pred_direction = np.diff(y_pred_flat, n=lag) > 0

        # Calculate accuracy
        correct_predictions = np.sum(true_direction == pred_direction)
        total_predictions = len(true_direction)

        accuracy = (correct_predictions / total_predictions) * 100
        return float(accuracy)

    except Exception as e:
        logger.error(f"Error calculating directional accuracy: {str(e)}")
        raise


def calculate_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    verbose: bool = True
) -> Dict[str, float]:
    """
    Calculate all performance metrics.

    Computes RMSE, MAE, MAPE, R², and directional accuracy in one call.

    Args:
        y_true: True values
        y_pred: Predicted values
        verbose: Whether to print metrics (default: True)

    Returns:
        Dictionary containing all metrics:
            - 'rmse': Root Mean Squared Error
            - 'mae': Mean Absolute Error
            - 'mape': Mean Absolute Percentage Error
            - 'r2': R-squared score
            - 'directional_accuracy': Directional accuracy percentage

    Raises:
        ValueError: If arrays have different shapes or are empty
    """
    _validate_inputs(y_true, y_pred)

    try:
        metrics = {
            'rmse': calculate_rmse(y_true, y_pred),
            'mae': calculate_mae(y_true, y_pred),
            'mape': calculate_mape(y_true, y_pred),
            'r2': calculate_r2(y_true, y_pred),
            'directional_accuracy': calculate_directional_accuracy(y_true, y_pred)
        }

        if verbose:
            logger.info("="*60)
            logger.info("Performance Metrics")
            logger.info("="*60)
            logger.info(f"RMSE:                  {metrics['rmse']:.6f}")
            logger.info(f"MAE:                   {metrics['mae']:.6f}")
            logger.info(f"MAPE:                  {metrics['mape']:.2f}%")
            logger.info(f"R² Score:              {metrics['r2']:.6f}")
            logger.info(f"Directional Accuracy:  {metrics['directional_accuracy']:.2f}%")
            logger.info("="*60)

        return metrics

    except Exception as e:
        logger.error(f"Error calculating metrics: {str(e)}")
        raise


def calculate_metrics_with_confidence(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lower_bound: Optional[np.ndarray] = None,
    upper_bound: Optional[np.ndarray] = None,
    verbose: bool = True
) -> Dict[str, float]:
    """
    Calculate metrics including confidence interval coverage.

    Args:
        y_true: True values
        y_pred: Predicted values
        lower_bound: Lower confidence bound (optional)
        upper_bound: Upper confidence bound (optional)
        verbose: Whether to print metrics

    Returns:
        Dictionary containing metrics and coverage statistics

    Raises:
        ValueError: If arrays have different shapes or are empty
    """
    _validate_inputs(y_true, y_pred)

    try:
        # Calculate base metrics
        metrics = calculate_all_metrics(y_true, y_pred, verbose=False)

        # Calculate confidence interval coverage if bounds provided
        if lower_bound is not None and upper_bound is not None:
            _validate_inputs(y_true, lower_bound)
            _validate_inputs(y_true, upper_bound)

            y_true_flat = y_true.flatten()
            lower_flat = lower_bound.flatten()
            upper_flat = upper_bound.flatten()

            # Coverage: percentage of true values within confidence interval
            within_interval = np.logical_and(
                y_true_flat >= lower_flat,
                y_true_flat <= upper_flat
            )
            coverage = np.mean(within_interval) * 100

            # Average interval width
            avg_interval_width = np.mean(upper_flat - lower_flat)

            metrics['coverage'] = float(coverage)
            metrics['avg_interval_width'] = float(avg_interval_width)

        if verbose:
            logger.info("="*60)
            logger.info("Performance Metrics with Confidence Intervals")
            logger.info("="*60)
            logger.info(f"RMSE:                  {metrics['rmse']:.6f}")
            logger.info(f"MAE:                   {metrics['mae']:.6f}")
            logger.info(f"MAPE:                  {metrics['mape']:.2f}%")
            logger.info(f"R² Score:              {metrics['r2']:.6f}")
            logger.info(f"Directional Accuracy:  {metrics['directional_accuracy']:.2f}%")

            if 'coverage' in metrics:
                logger.info(f"CI Coverage:           {metrics['coverage']:.2f}%")
                logger.info(f"Avg Interval Width:    {metrics['avg_interval_width']:.6f}")

            logger.info("="*60)

        return metrics

    except Exception as e:
        logger.error(f"Error calculating metrics with confidence: {str(e)}")
        raise


def _validate_inputs(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    """
    Validate input arrays for metric calculation.

    Args:
        y_true: True values
        y_pred: Predicted values

    Raises:
        ValueError: If arrays are invalid
        TypeError: If inputs are not numpy arrays
    """
    if not isinstance(y_true, np.ndarray):
        raise TypeError(f"y_true must be numpy array, got {type(y_true)}")

    if not isinstance(y_pred, np.ndarray):
        raise TypeError(f"y_pred must be numpy array, got {type(y_pred)}")

    if y_true.size == 0:
        raise ValueError("y_true is empty")

    if y_pred.size == 0:
        raise ValueError("y_pred is empty")

    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"Shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}"
        )


def compare_models(
    y_true: np.ndarray,
    predictions_dict: Dict[str, np.ndarray],
    verbose: bool = True
) -> Dict[str, Dict[str, float]]:
    """
    Compare multiple models' predictions.

    Args:
        y_true: True values
        predictions_dict: Dictionary of {model_name: predictions}
        verbose: Whether to print comparison

    Returns:
        Dictionary of {model_name: metrics_dict}

    Raises:
        ValueError: If inputs are invalid
    """
    if not predictions_dict:
        raise ValueError("predictions_dict is empty")

    results = {}

    for model_name, y_pred in predictions_dict.items():
        try:
            metrics = calculate_all_metrics(y_true, y_pred, verbose=False)
            results[model_name] = metrics
        except Exception as e:
            logger.error(f"Error calculating metrics for {model_name}: {str(e)}")
            continue

    if verbose and results:
        logger.info("="*80)
        logger.info("Model Comparison")
        logger.info("="*80)
        logger.info(f"{'Model':<20} {'RMSE':<12} {'MAE':<12} {'MAPE':<12} {'R²':<12} {'Dir Acc':<12}")
        logger.info("-"*80)

        for model_name, metrics in results.items():
            logger.info(
                f"{model_name:<20} "
                f"{metrics['rmse']:<12.6f} "
                f"{metrics['mae']:<12.6f} "
                f"{metrics['mape']:<12.2f} "
                f"{metrics['r2']:<12.6f} "
                f"{metrics['directional_accuracy']:<12.2f}"
            )

        logger.info("="*80)

        # Find best model for each metric
        best_rmse = min(results.items(), key=lambda x: x[1]['rmse'])
        best_mae = min(results.items(), key=lambda x: x[1]['mae'])
        best_r2 = max(results.items(), key=lambda x: x[1]['r2'])

        logger.info(f"Best RMSE: {best_rmse[0]} ({best_rmse[1]['rmse']:.6f})")
        logger.info(f"Best MAE:  {best_mae[0]} ({best_mae[1]['mae']:.6f})")
        logger.info(f"Best R²:   {best_r2[0]} ({best_r2[1]['r2']:.6f})")
        logger.info("="*80)

    return results
