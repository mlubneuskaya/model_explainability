"""
Plotting utilities for MEEA.

All functions return Matplotlib Figure objects so they can be rendered in
standalone scripts and embedded in the Streamlit dashboard without conflict.
"""

import logging
from typing import Optional

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap

matplotlib.use("Agg")  # non-interactive backend safe for Streamlit and Docker

logger = logging.getLogger(__name__)


def plot_shap_summary(
    shap_values: shap.Explanation,
    max_display: int = 15,
    title: str = "SHAP Global Summary (Beeswarm)",
) -> plt.Figure:
    """
    Generate a SHAP beeswarm summary plot showing global feature importance.

    Args:
        shap_values: shap.Explanation computed over the dataset (positive class).
        max_display: Maximum number of features to show.
        title: Plot title string.

    Returns:
        Matplotlib Figure.
    """
    logger.info("Generating SHAP beeswarm summary plot.")
    try:
        plt.figure()
        shap.plots.beeswarm(shap_values, max_display=max_display, show=False)
        fig = plt.gcf()
        fig.set_size_inches(10, 6)
        fig.axes[0].set_title(title, fontsize=13, pad=10)
        fig.tight_layout()
        return fig
    except Exception:
        logger.exception("Failed to render SHAP beeswarm plot.")
        raise


def plot_shap_waterfall(
    shap_values: shap.Explanation,
    instance_idx: int = 0,
    title: str = "SHAP Local Waterfall",
) -> plt.Figure:
    """
    Generate a SHAP waterfall plot for a single prediction.

    Args:
        shap_values: shap.Explanation (single row or dataset slice, positive class).
        instance_idx: Row index to visualise when shap_values covers multiple rows.
        title: Plot title string.

    Returns:
        Matplotlib Figure.
    """
    logger.info(f"Generating SHAP waterfall plot for instance {instance_idx}.")
    try:
        plt.figure()
        shap.plots.waterfall(shap_values[instance_idx], show=False)
        fig = plt.gcf()
        fig.set_size_inches(10, 5)
        fig.axes[0].set_title(title, fontsize=13, pad=10)
        fig.tight_layout()
        return fig
    except Exception:
        logger.exception("Failed to render SHAP waterfall plot.")
        raise


def plot_shap_dependence(
    shap_values: shap.Explanation,
    X: pd.DataFrame,
    feature: str,
    interaction_feature: Optional[str] = None,
    title: Optional[str] = None,
) -> plt.Figure:
    """
    Generate a SHAP dependence / interaction scatter plot.

    Args:
        shap_values: shap.Explanation computed over the dataset (positive class).
        X: Feature matrix corresponding to shap_values.
        feature: Primary feature plotted on the x-axis.
        interaction_feature: Optional feature used for colour-coded interaction display.
        title: Plot title (auto-generated from feature name if None).

    Returns:
        Matplotlib Figure.
    """
    auto_title = title or (
        f"SHAP Dependence: {feature}"
        + (f" (interaction: {interaction_feature})" if interaction_feature else "")
    )
    logger.info(f"Generating SHAP dependence plot for '{feature}'.")
    try:
        fig, ax = plt.subplots(figsize=(9, 5))
        colour = shap_values[:, interaction_feature] if interaction_feature else None
        shap.plots.scatter(shap_values[:, feature], color=colour, ax=ax, show=False)
        ax.set_title(auto_title, fontsize=13, pad=10)
        fig.tight_layout()
        return fig
    except Exception:
        logger.exception(f"Failed to render SHAP dependence plot for '{feature}'.")
        raise


def plot_proxy_heatmap(
    correlation_df: pd.DataFrame,
    title: str = "Proxy Correlation Heatmap (Spearman ρ)",
) -> plt.Figure:
    """
    Render a heatmap of Spearman correlations between features and protected attributes.

    Args:
        correlation_df: DataFrame with features as index and protected attributes as columns.
        title: Plot title string.

    Returns:
        Matplotlib Figure.
    """
    logger.info("Generating proxy correlation heatmap.")
    try:
        fig_height = max(4, len(correlation_df) * 0.5 + 1)
        fig, ax = plt.subplots(figsize=(max(5, len(correlation_df.columns) * 2.5), fig_height))
        sns.heatmap(
            correlation_df,
            annot=True,
            fmt=".2f",
            cmap="RdYlGn_r",
            center=0,
            vmin=-1,
            vmax=1,
            ax=ax,
            linewidths=0.5,
            linecolor="white",
        )
        ax.set_title(title, fontsize=13, pad=10)
        fig.tight_layout()
        return fig
    except Exception:
        logger.exception("Failed to render proxy correlation heatmap.")
        raise
