"""
Edge case detection for MEEA.

Identifies two categories of problematic predictions:
  - High-Confidence Errors: model is certain yet wrong.
  - Boundary Cases: model probability hovers near 0.5 (low certainty).
"""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def find_high_confidence_errors(
    X: pd.DataFrame,
    y_true: pd.Series,
    proba: np.ndarray,
    confidence_threshold: float = 0.8,
    positive_class_idx: int = 1,
) -> pd.DataFrame:
    """
    Find samples where the model predicts confidently but incorrectly.

    A high-confidence error is defined as a sample where the maximum class
    probability exceeds `confidence_threshold` yet the predicted label disagrees
    with the true label.

    Args:
        X: Feature matrix (n_samples × n_features).
        y_true: True binary labels, aligned with X.
        proba: Model probability matrix, shape (n_samples, n_classes).
        confidence_threshold: Minimum max-class probability to count as "confident".
        positive_class_idx: Column of `proba` corresponding to the positive class.

    Returns:
        DataFrame of error samples with added columns:
        prob_positive, predicted, true_label.

    Raises:
        ValueError: If X, y_true, and proba have mismatched row counts.
    """
    if not (len(X) == len(y_true) == len(proba)):
        raise ValueError("X, y_true, and proba must have the same number of rows.")

    prob_pos = proba[:, positive_class_idx]
    predicted = (prob_pos >= 0.5).astype(int)
    max_prob = np.max(proba, axis=1)

    mask = (predicted != y_true.values) & (max_prob >= confidence_threshold)
    result = X[mask].copy()
    result["prob_positive"] = prob_pos[mask]
    result["predicted"] = predicted[mask]
    result["true_label"] = y_true.values[mask]

    logger.info(
        f"High-confidence errors: {mask.sum()} / {len(X)} "
        f"(confidence ≥ {confidence_threshold})"
    )
    return result


def find_boundary_cases(
    X: pd.DataFrame,
    proba: np.ndarray,
    lower: float = 0.49,
    upper: float = 0.51,
    positive_class_idx: int = 1,
) -> pd.DataFrame:
    """
    Find samples whose positive-class probability falls within a narrow decision-boundary band.

    These samples are the most sensitive to small feature perturbations.

    Args:
        X: Feature matrix (n_samples × n_features).
        proba: Model probability matrix, shape (n_samples, n_classes).
        lower: Lower bound of the boundary probability range (inclusive).
        upper: Upper bound of the boundary probability range (inclusive).
        positive_class_idx: Column of `proba` for the positive class.

    Returns:
        DataFrame of boundary samples with added column: prob_positive.
    """
    prob_pos = proba[:, positive_class_idx]
    mask = (prob_pos >= lower) & (prob_pos <= upper)
    result = X[mask].copy()
    result["prob_positive"] = prob_pos[mask]

    logger.info(
        f"Boundary cases: {mask.sum()} / {len(X)} "
        f"(P ∈ [{lower}, {upper}])"
    )
    return result


def run_edge_case_analysis(
    X: pd.DataFrame,
    y_true: pd.Series,
    proba: np.ndarray,
    cfg: dict,
) -> dict[str, pd.DataFrame]:
    """
    Run both high-confidence error detection and boundary case detection.

    Args:
        X: Feature matrix.
        y_true: True labels.
        proba: Model probability matrix.
        cfg: Project config dict (reads thresholds from cfg['thresholds']).

    Returns:
        Dict with keys 'high_confidence_errors' and 'boundary_cases', each a DataFrame.
    """
    thresholds = cfg.get("thresholds", {})
    hce = find_high_confidence_errors(
        X,
        y_true,
        proba,
        confidence_threshold=thresholds.get("high_confidence_threshold", 0.8),
    )
    bc = find_boundary_cases(
        X,
        proba,
        lower=thresholds.get("edge_case_prob_lower", 0.49),
        upper=thresholds.get("edge_case_prob_upper", 0.51),
    )
    return {"high_confidence_errors": hce, "boundary_cases": bc}
