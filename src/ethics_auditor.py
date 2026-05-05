"""
Ethics auditor for MEEA — proxy feature detection and disparate impact analysis.

Uses Spearman correlation to surface proxy features and the 4/5ths rule
(disparate impact ratio) to flag demographic group inequities.
"""

import logging
from typing import Any

import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


class EthicsAuditor:
    """
    Audits a dataset for proxy features and disparate impact across protected attributes.

    Args:
        protected_attributes: Column names treated as protected (e.g. ['age']).
        proxy_threshold: Absolute Spearman rho above which a feature is flagged as proxy.
        disparate_impact_threshold: Minimum acceptable approval-rate ratio (default 0.8).
    """

    def __init__(
        self,
        protected_attributes: list[str],
        proxy_threshold: float = 0.6,
        disparate_impact_threshold: float = 0.8,
    ) -> None:
        self.protected_attributes = protected_attributes
        self.proxy_threshold = proxy_threshold
        self.disparate_impact_threshold = disparate_impact_threshold

    def compute_proxy_correlations(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute Spearman correlations between every non-protected feature and each
        protected attribute.

        Args:
            df: Feature-only DataFrame (target column must be excluded by caller).

        Returns:
            DataFrame indexed by feature name, columns are protected attribute names,
            values are Spearman rho coefficients in [-1, 1].
        """
        non_protected = [c for c in df.columns if c not in self.protected_attributes]
        corr_data: dict[str, dict[str, float]] = {}

        for attr in self.protected_attributes:
            if attr not in df.columns:
                logger.warning(f"Protected attribute '{attr}' not in DataFrame; skipping.")
                continue
            attr_corrs: dict[str, float] = {}
            for feat in non_protected:
                try:
                    rho, _ = stats.spearmanr(df[attr], df[feat])
                    attr_corrs[feat] = round(float(rho), 4)
                except Exception:
                    logger.warning(f"Spearman correlation failed for '{feat}' vs '{attr}'.")
                    attr_corrs[feat] = 0.0
            corr_data[attr] = attr_corrs

        corr_df = pd.DataFrame(corr_data)
        logger.info(
            f"Proxy correlations computed ({len(non_protected)} features × "
            f"{len(self.protected_attributes)} protected attributes)."
        )
        return corr_df

    def flag_proxies(self, corr_df: pd.DataFrame) -> list[str]:
        """
        Identify features whose maximum absolute correlation with any protected attribute
        meets or exceeds the proxy threshold.

        Args:
            corr_df: Output of compute_proxy_correlations().

        Returns:
            List of proxy feature names.
        """
        mask = corr_df.abs().max(axis=1) >= self.proxy_threshold
        proxies: list[str] = corr_df[mask].index.tolist()

        if proxies:
            logger.warning(
                f"Proxy features detected (threshold={self.proxy_threshold}): {proxies}"
            )
        else:
            logger.info("No proxy features detected above threshold.")
        return proxies

    def disparate_impact(
        self,
        df: pd.DataFrame,
        target_col: str,
        attribute: str,
        bins: list[float],
        labels: list[str],
    ) -> pd.DataFrame:
        """
        Evaluate disparate impact across demographic groups for a protected attribute.

        Ratio = group approval rate / highest approval rate across all groups.
        Values below the threshold indicate potential disparate impact (4/5ths rule).

        Args:
            df: DataFrame with features and the binary target column.
            target_col: Binary outcome column name.
            attribute: Protected attribute column to group by.
            bins: Bin edges defining demographic groups (e.g. [18, 35, 50, 100]).
            labels: Human-readable labels for each bin.

        Returns:
            DataFrame with columns: group, n, approval_rate, disparate_impact_ratio, flagged.

        Raises:
            ValueError: If attribute or target_col is absent from df.
        """
        if attribute not in df.columns:
            raise ValueError(f"Protected attribute '{attribute}' not found in DataFrame.")
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found in DataFrame.")

        temp = df[[attribute, target_col]].copy()
        temp["_group"] = pd.cut(temp[attribute], bins=bins, labels=labels, right=False)

        group_stats = (
            temp.groupby("_group", observed=True)[target_col]
            .agg(["mean", "count"])
            .rename(columns={"mean": "approval_rate", "count": "n"})
            .reset_index()
            .rename(columns={"_group": "group"})
        )

        max_rate = group_stats["approval_rate"].max()
        group_stats["disparate_impact_ratio"] = (
            (group_stats["approval_rate"] / max_rate).round(4)
            if max_rate > 0
            else 0.0
        )
        group_stats["flagged"] = (
            group_stats["disparate_impact_ratio"] < self.disparate_impact_threshold
        )

        flagged_groups = group_stats.loc[group_stats["flagged"], "group"].tolist()
        if flagged_groups:
            logger.warning(
                f"Disparate impact detected for '{attribute}' groups: {flagged_groups} "
                f"(threshold={self.disparate_impact_threshold})"
            )
        else:
            logger.info(f"No disparate impact detected for '{attribute}'.")

        return group_stats

    def full_audit(
        self,
        df: pd.DataFrame,
        target_col: str,
        age_bins: list[float],
        age_labels: list[str],
    ) -> dict[str, Any]:
        """
        Run a complete ethics audit: proxy detection and disparate impact for all
        protected attributes.

        Args:
            df: Dataset with features and target column.
            target_col: Binary outcome column name.
            age_bins: Bin edges for grouping the 'age' attribute.
            age_labels: Labels for each age group.

        Returns:
            Dict with keys:
                - proxy_correlations: pd.DataFrame
                - proxy_features: list[str]
                - disparate_impact: dict[str, pd.DataFrame]
        """
        feature_df = df.drop(columns=[target_col], errors="ignore")
        corr_df = self.compute_proxy_correlations(feature_df)
        proxies = self.flag_proxies(corr_df)

        di_results: dict[str, pd.DataFrame] = {}
        for attr in self.protected_attributes:
            if attr == "age":
                di_results[attr] = self.disparate_impact(
                    df, target_col, attr, age_bins, age_labels
                )
            else:
                logger.info(f"Disparate impact binning not configured for '{attr}'; skipping.")

        return {
            "proxy_correlations": corr_df,
            "proxy_features": proxies,
            "disparate_impact": di_results,
        }
