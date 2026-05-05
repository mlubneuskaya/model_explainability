"""
Rule-based feature recommendation engine for MEEA.

Two recommendation types:
  - REMOVE: proxy features that also carry significant SHAP importance.
  - TRANSFORM: features whose SHAP dependence exhibits strong non-linearity.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
import shap

logger = logging.getLogger(__name__)


def recommend_removals(
    proxy_features: list[str],
    shap_importance: pd.Series,
    shap_threshold_pct: float = 0.05,
) -> list[dict]:
    """
    Suggest removing features that are simultaneously proxies and SHAP-important.

    A feature qualifies for removal when it is flagged as a proxy *and* its mean
    absolute SHAP value accounts for at least `shap_threshold_pct` of total importance.

    Args:
        proxy_features: Features flagged by EthicsAuditor.flag_proxies().
        shap_importance: Mean absolute SHAP value per feature (pd.Series, feature-indexed).
        shap_threshold_pct: Minimum fraction of total importance to trigger removal.

    Returns:
        List of recommendation dicts: {feature, action, reason, importance_pct}.
    """
    total = shap_importance.sum()
    recommendations: list[dict] = []

    for feat in proxy_features:
        if feat not in shap_importance.index:
            logger.debug(f"Proxy '{feat}' absent from SHAP importance index; skipped.")
            continue
        pct = shap_importance[feat] / total if total > 0 else 0.0
        if pct >= shap_threshold_pct:
            recommendations.append(
                {
                    "feature": feat,
                    "action": "REMOVE",
                    "reason": (
                        f"'{feat}' is a proxy for a protected attribute and contributes "
                        f"{pct:.1%} of total SHAP importance."
                    ),
                    "importance_pct": round(pct, 4),
                }
            )
            logger.warning(f"REMOVE recommended: '{feat}' (proxy, {pct:.1%} SHAP share).")
        else:
            logger.info(f"Proxy '{feat}' has low SHAP share ({pct:.1%}); no removal needed.")

    return recommendations


def recommend_transformations(
    shap_values: shap.Explanation,
    X: pd.DataFrame,
    nonlinearity_threshold: float = 0.3,
) -> list[dict]:
    """
    Suggest feature transformations where SHAP dependence shows strong non-linearity.

    Non-linearity is approximated by the coefficient of variation (CV = std / |mean|)
    of per-bin mean SHAP values. A high CV indicates the SHAP effect changes
    substantially across the feature's range, suggesting a monotone transformation
    (log, sqrt, binning) could stabilise the relationship.

    Args:
        shap_values: Global shap.Explanation object (positive class, 2-D values).
        X: Feature matrix corresponding to shap_values.
        nonlinearity_threshold: CV at or above which a transformation is recommended.

    Returns:
        List of recommendation dicts: {feature, action, reason, cv}.
    """
    # shap_values should already be 2-D (positive class selected by SHAPExplainer)
    shap_arr = shap_values.values
    feature_names = X.columns.tolist()
    recommendations: list[dict] = []

    for i, feat in enumerate(feature_names):
        try:
            feat_vals = X[feat].values
            shap_feat = shap_arr[:, i]

            n_bins = 10
            _, edges = np.histogram(feat_vals, bins=n_bins)
            bin_idx = np.digitize(feat_vals, edges[:-1]) - 1

            bin_means = np.array(
                [
                    shap_feat[bin_idx == b].mean() if (bin_idx == b).any() else 0.0
                    for b in range(n_bins)
                ]
            )
            std = float(np.std(bin_means))
            mean_abs = float(np.abs(np.mean(bin_means)))
            cv = std / mean_abs if mean_abs > 1e-8 else 0.0

            if cv >= nonlinearity_threshold:
                recommendations.append(
                    {
                        "feature": feat,
                        "action": "TRANSFORM",
                        "reason": (
                            f"'{feat}' has non-linear SHAP dependence (CV={cv:.2f}). "
                            "Consider log, sqrt, or equal-frequency binning."
                        ),
                        "cv": round(cv, 4),
                    }
                )
                logger.info(f"TRANSFORM recommended: '{feat}' (CV={cv:.2f}).")
        except Exception:
            logger.warning(f"Non-linearity check failed for '{feat}'.", exc_info=True)

    return recommendations


def build_action_plan(
    proxy_features: list[str],
    shap_values: shap.Explanation,
    X: pd.DataFrame,
    shap_importance: Optional[pd.Series] = None,
) -> list[dict]:
    """
    Combine removal and transformation recommendations into a prioritised action plan.

    Features recommended for removal are excluded from transformation recommendations
    (REMOVE takes priority). The plan is sorted so REMOVE actions appear first,
    followed by TRANSFORM actions ordered by SHAP importance share.

    Args:
        proxy_features: Features flagged as proxies by the ethics auditor.
        shap_values: Global shap.Explanation (positive class, 2-D values).
        X: Feature matrix.
        shap_importance: Pre-computed mean absolute SHAP per feature. Derived from
                         shap_values when not provided.

    Returns:
        Sorted list of recommendation dicts (REMOVE first, then TRANSFORM).
    """
    if shap_importance is None:
        importance_arr = np.abs(shap_values.values).mean(axis=0)
        shap_importance = pd.Series(importance_arr, index=X.columns)

    removals = recommend_removals(proxy_features, shap_importance)
    remove_feats = {r["feature"] for r in removals}

    transforms = recommend_transformations(shap_values, X)
    transforms = [t for t in transforms if t["feature"] not in remove_feats]

    plan = removals + transforms
    plan.sort(
        key=lambda r: (r["action"] != "REMOVE", -r.get("importance_pct", r.get("cv", 0)))
    )

    logger.info(
        f"Action plan: {len(removals)} removal(s), {len(transforms)} transformation(s)."
    )
    return plan
