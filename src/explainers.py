"""
SHAP and LIME explainability wrappers for MEEA.

Provides a unified interface for computing local and global feature
importances, plus a disagreement-detection utility that flags cases where
the two methods identify significantly different top features.
"""

import logging
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

logger = logging.getLogger(__name__)


class SHAPExplainer:
    """
    Wraps shap.Explainer with automatic backend selection and class-index handling.

    Args:
        model: Trained scikit-learn estimator.
        X_train: Training data used to build the background distribution.
        feature_names: Ordered list of feature column names.
    """

    def __init__(
        self,
        model: Any,
        X_train: pd.DataFrame,
        feature_names: list[str],
    ) -> None:
        self.model = model
        self.feature_names = feature_names
        logger.info("Initialising SHAP explainer...")
        try:
            self.explainer = shap.Explainer(model, X_train)
            logger.info(f"SHAP backend: {type(self.explainer).__name__}")
        except Exception:
            logger.warning("Default SHAP Explainer failed; falling back to KernelExplainer.")
            background = shap.sample(X_train, min(100, len(X_train)))
            self.explainer = shap.KernelExplainer(model.predict_proba, background)

    def _extract_positive_class(self, sv: shap.Explanation) -> shap.Explanation:
        """Return positive-class SHAP values for binary classifiers (3-D output)."""
        if hasattr(sv, "values") and isinstance(sv.values, np.ndarray) and sv.values.ndim == 3:
            return sv[:, :, 1]
        return sv

    def global_values(self, X: pd.DataFrame) -> shap.Explanation:
        """
        Compute SHAP values for the entire dataset.

        Args:
            X: Feature matrix (n_samples × n_features).

        Returns:
            shap.Explanation with positive-class values for binary classifiers.
        """
        logger.info(f"Computing global SHAP values for {len(X)} samples...")
        try:
            sv = self.explainer(X, check_additivity=False)
            return self._extract_positive_class(sv)
        except TypeError:
            sv = self.explainer(X)
            return self._extract_positive_class(sv)
        except Exception:
            logger.exception("Failed to compute global SHAP values.")
            raise

    def local_values(self, instance: pd.DataFrame) -> shap.Explanation:
        """
        Compute SHAP values for a single prediction instance.

        Args:
            instance: Single-row DataFrame.

        Returns:
            shap.Explanation for the instance (positive class).
        """
        try:
            sv = self.explainer(instance, check_additivity=False)
            return self._extract_positive_class(sv)
        except TypeError:
            sv = self.explainer(instance)
            return self._extract_positive_class(sv)
        except Exception:
            logger.exception("Failed to compute local SHAP values.")
            raise

    def top_features(self, instance: pd.DataFrame, n: int = 5) -> list[str]:
        """
        Return the top-n features by absolute SHAP importance for a single prediction.

        Args:
            instance: Single-row DataFrame.
            n: Number of features to return.

        Returns:
            Feature names sorted by descending absolute SHAP value.
        """
        sv = self.local_values(instance)
        abs_vals = np.abs(sv.values[0])
        top_idx = np.argsort(abs_vals)[::-1][:n]
        return [self.feature_names[i] for i in top_idx]

    def mean_absolute_importance(self, X: pd.DataFrame) -> pd.Series:
        """
        Compute mean absolute SHAP value per feature over the dataset.

        Args:
            X: Feature matrix.

        Returns:
            Series indexed by feature name, sorted descending.
        """
        sv = self.global_values(X)
        importance = np.abs(sv.values).mean(axis=0)
        return pd.Series(importance, index=self.feature_names).sort_values(ascending=False)


class LIMEExplainer:
    """
    Wraps LimeTabularExplainer for consistent local explanations.

    Args:
        X_train: Training data for neighbourhood sampling.
        feature_names: Ordered list of feature column names.
        class_names: Optional list of class label strings.
        mode: 'classification' or 'regression'.
        random_state: Seed for LIME's sampling.
    """

    def __init__(
        self,
        X_train: pd.DataFrame,
        feature_names: list[str],
        class_names: Optional[list[str]] = None,
        mode: str = "classification",
        random_state: int = 42,
    ) -> None:
        self.feature_names = feature_names
        logger.info("Initialising LIME explainer...")
        self.explainer = LimeTabularExplainer(
            training_data=X_train.values,
            feature_names=feature_names,
            class_names=class_names or ["Denied", "Approved"],
            mode=mode,
            random_state=random_state,
        )

    def explain_instance(
        self,
        instance: np.ndarray,
        predict_fn: Callable,
        num_features: int = 10,
        num_samples: int = 1000,
    ):
        """
        Produce a LIME explanation for a single observation.

        Args:
            instance: 1-D numpy array of feature values.
            predict_fn: Model's predict_proba callable.
            num_features: Features to include in the explanation.
            num_samples: Neighbourhood samples to generate.

        Returns:
            lime.explanation.Explanation object.
        """
        try:
            return self.explainer.explain_instance(
                data_row=instance,
                predict_fn=predict_fn,
                num_features=num_features,
                num_samples=num_samples,
            )
        except Exception:
            logger.exception("LIME explanation failed.")
            raise

    def top_features(
        self,
        instance: np.ndarray,
        predict_fn: Callable,
        n: int = 5,
    ) -> list[str]:
        """
        Return the top-n features from a LIME explanation by absolute weight.

        LIME returns descriptions like "0.3 < age <= 0.7"; this method matches
        each description back to the known feature names list.

        Args:
            instance: 1-D numpy array.
            predict_fn: Model's predict_proba callable.
            n: Number of top features.

        Returns:
            List of matched feature names, sorted by descending absolute weight.
        """
        exp = self.explain_instance(instance, predict_fn, num_features=n)
        feature_weights = sorted(exp.as_list(), key=lambda x: abs(x[1]), reverse=True)
        top_names: list[str] = []
        for feat_desc, _ in feature_weights[:n]:
            matched = next(
                (f for f in self.feature_names if f in feat_desc),
                feat_desc,
            )
            top_names.append(matched)
        return top_names


def compare_shap_lime(
    shap_top: list[str],
    lime_top: list[str],
    min_agreement: int = 3,
) -> dict:
    """
    Compare top features from SHAP and LIME and flag significant disagreements.

    Disagreement is raised when fewer than `min_agreement` features appear in
    both ranked lists — indicating the two methods attribute the prediction to
    different parts of the input space.

    Args:
        shap_top: Top-n features ranked by SHAP.
        lime_top: Top-n features ranked by LIME.
        min_agreement: Minimum shared features before flagging.

    Returns:
        Dict with keys: shap_top, lime_top, shared_features, agreement_count, disagreement.
    """
    shared = list(set(shap_top) & set(lime_top))
    disagreement = len(shared) < min_agreement
    result = {
        "shap_top": shap_top,
        "lime_top": lime_top,
        "shared_features": shared,
        "agreement_count": len(shared),
        "disagreement": disagreement,
    }
    if disagreement:
        logger.warning(
            f"SHAP/LIME disagreement: {len(shared)} shared features "
            f"(min={min_agreement}). SHAP={shap_top} | LIME={lime_top}"
        )
    else:
        logger.info(f"SHAP/LIME agreement OK ({len(shared)} shared features).")
    return result
