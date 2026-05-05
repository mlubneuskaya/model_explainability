"""
Streamlit dashboard for MEEA — interactive model explainability and ethics audit.

Two tabs:
  - Global Explanations: SHAP summary, dependence plots, proxy heatmap, disparate impact.
  - What-If Sandbox: per-feature sliders with live LIME/SHAP updates and action plan.
"""

import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import yaml

# Ensure src is importable when launched from the project root or inside Docker
_PROJECT_ROOT = Path(__file__).parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.edge_cases import run_edge_case_analysis
from src.ethics_auditor import EthicsAuditor
from src.explainers import LIMEExplainer, SHAPExplainer, compare_shap_lime
from src.recommender import build_action_plan
from src.visualizer import (
    plot_proxy_heatmap,
    plot_shap_dependence,
    plot_shap_summary,
    plot_shap_waterfall,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s - %(message)s")
logger = logging.getLogger(__name__)

_CONFIG_PATH = _PROJECT_ROOT / "config.yaml"


# ---------------------------------------------------------------------------
# Artifact directories
# ---------------------------------------------------------------------------

_MODELS_DIR = _PROJECT_ROOT / "models"
_DATA_RAW_DIR = _PROJECT_ROOT / "data" / "raw"
_NON_MODEL_STEMS = {"scaler", "test_data"}


# ---------------------------------------------------------------------------
# Artifact discovery
# ---------------------------------------------------------------------------

def _available_models() -> dict[str, Path]:
    """Return {stem: path} for every loadable model file in models/."""
    found: dict[str, Path] = {}
    for ext in ("*.joblib", "*.pkl"):
        for p in sorted(_MODELS_DIR.glob(ext)):
            if p.stem not in _NON_MODEL_STEMS:
                found[p.stem] = p
    return found


def _available_datasets() -> dict[str, Path]:
    """Return {filename: path} for every CSV in data/raw/."""
    return {p.name: p for p in sorted(_DATA_RAW_DIR.glob("*.csv"))}


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def _load_config() -> dict:
    """Load and cache project config from config.yaml."""
    try:
        with open(_CONFIG_PATH) as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        st.error(f"config.yaml not found at {_CONFIG_PATH}. Run from the project root.")
        st.stop()


@st.cache_resource(show_spinner=False)
def _load_model(path_str: str):
    """Load and cache a model by its absolute path string."""
    try:
        return joblib.load(path_str)
    except Exception:
        logger.exception(f"Failed to load model from {path_str}.")
        raise


@st.cache_data(show_spinner=False)
def _load_dataset(path_str: str) -> pd.DataFrame:
    """Load and cache a CSV dataset by its absolute path string."""
    try:
        return pd.read_csv(path_str)
    except Exception:
        logger.exception(f"Failed to load dataset from {path_str}.")
        raise


# ---------------------------------------------------------------------------
# Tab renderers
# ---------------------------------------------------------------------------

def _render_global_tab(
    model,
    X: pd.DataFrame,
    y: pd.Series | None,
    feature_cols: list[str],
    cfg: dict,
) -> None:
    """Render the Global Explanations tab."""
    st.subheader("SHAP Global Summary")

    sample_size = min(300, len(X))
    X_sample = X.sample(n=sample_size, random_state=cfg["seed"])

    with st.spinner(f"Computing SHAP values on {sample_size} samples..."):
        try:
            shap_exp = SHAPExplainer(model, X_sample, feature_cols)
            sv = shap_exp.global_values(X_sample)
            st.session_state["_sv"] = sv
            st.session_state["_shap_exp"] = shap_exp
            st.session_state["_X_sample"] = X_sample
        except Exception as exc:
            st.error(f"SHAP computation failed: {exc}")
            logger.exception("SHAP global computation error.")
            return

    fig_summary = plot_shap_summary(sv, max_display=len(feature_cols))
    st.pyplot(fig_summary)

    st.subheader("SHAP Dependence Plot")
    col_a, col_b = st.columns(2)
    with col_a:
        primary = st.selectbox("Primary feature", feature_cols, key="dep_primary")
    with col_b:
        interaction = st.selectbox(
            "Interaction colour (optional)", ["None"] + feature_cols, key="dep_interaction"
        )
    fig_dep = plot_shap_dependence(sv, X_sample, primary, None if interaction == "None" else interaction)
    st.pyplot(fig_dep)

    # ----- Ethics Audit -----
    st.subheader("Ethics Audit")
    protected = cfg["data"]["protected_attributes"]
    auditor = EthicsAuditor(
        protected_attributes=protected,
        proxy_threshold=cfg["thresholds"]["proxy_correlation_threshold"],
        disparate_impact_threshold=cfg["ethics"]["disparate_impact_threshold"],
    )

    corr_df = auditor.compute_proxy_correlations(X)
    proxy_feats = auditor.flag_proxies(corr_df)
    st.session_state["_proxy_feats"] = proxy_feats

    st.markdown("**Proxy Correlation Heatmap**")
    fig_heat = plot_proxy_heatmap(corr_df)
    st.pyplot(fig_heat)

    if proxy_feats:
        st.warning(f"Proxy features detected: **{', '.join(proxy_feats)}**")
    else:
        st.success("No proxy features detected above correlation threshold.")

    if y is not None:
        st.markdown("**Disparate Impact by Age Group**")
        target_col = cfg["data"]["target_column"]
        full_df = X.copy()
        full_df[target_col] = y.values
        age_bins = cfg["ethics"]["age_group_bins"]
        age_labels = cfg["ethics"]["age_group_labels"]
        di_df = auditor.disparate_impact(full_df, target_col, "age", age_bins, age_labels)
        st.dataframe(
            di_df.style.apply(
                lambda col: [
                    "background-color: #ffcccc" if v is True else "" for v in col
                ]
                if col.name == "flagged"
                else [""] * len(col),
                axis=0,
            )
        )

    # ----- Edge Cases -----
    if y is not None:
        st.subheader("Edge Case Summary")
        with st.spinner("Running edge case analysis..."):
            try:
                proba = model.predict_proba(X)
                edge_results = run_edge_case_analysis(X, y, proba, cfg)
                hce = edge_results["high_confidence_errors"]
                bc = edge_results["boundary_cases"]
                c1, c2 = st.columns(2)
                c1.metric("High-Confidence Errors", len(hce))
                c2.metric("Boundary Cases", len(bc))
                with st.expander("View high-confidence errors"):
                    st.dataframe(hce.head(50))
                with st.expander("View boundary cases"):
                    st.dataframe(bc.head(50))
            except Exception as exc:
                st.warning(f"Edge case analysis failed: {exc}")


def _render_whatif_tab(
    model,
    X: pd.DataFrame,
    feature_cols: list[str],
    cfg: dict,
) -> None:
    """Render the What-If Sandbox tab."""
    st.subheader("What-If Sandbox")
    st.caption("Move the sliders to see how feature changes affect the prediction in real time.")

    input_vals: dict[str, float] = {}
    cols = st.columns(3)
    for i, feat in enumerate(feature_cols):
        f_min = float(X[feat].min())
        f_max = float(X[feat].max())
        f_mean = float(X[feat].mean())
        step = (f_max - f_min) / 200
        with cols[i % 3]:
            input_vals[feat] = st.slider(
                feat.replace("_", " ").title(),
                min_value=f_min,
                max_value=f_max,
                value=f_mean,
                step=step,
                key=f"slider_{feat}",
            )

    instance_df = pd.DataFrame([input_vals])
    instance_arr = instance_df.values[0]

    st.markdown("---")
    col_lime, col_shap = st.columns(2)

    # LIME
    with col_lime:
        st.markdown("#### LIME Local Explanation")
        with st.spinner("Computing LIME..."):
            try:
                lime_exp_obj = LIMEExplainer(X, feature_cols, random_state=cfg["seed"])
                lime_exp = lime_exp_obj.explain_instance(
                    instance_arr,
                    predict_fn=model.predict_proba,
                    num_features=len(feature_cols),
                )
                proba_lime = lime_exp.predict_proba
                st.metric("P(Denied)", f"{proba_lime[0]:.3f}")
                st.metric("P(Approved)", f"{proba_lime[1]:.3f}")

                lime_top = lime_exp_obj.top_features(
                    instance_arr, model.predict_proba, n=cfg["thresholds"]["shap_lime_top_n"]
                )
                st.markdown("**Top features (LIME)**")
                for rank, feat in enumerate(lime_top, 1):
                    st.write(f"{rank}. {feat}")
            except Exception as exc:
                st.warning(f"LIME failed: {exc}")
                lime_top = []

    # SHAP
    with col_shap:
        st.markdown("#### SHAP Local Waterfall")
        with st.spinner("Computing SHAP..."):
            try:
                shap_exp = SHAPExplainer(model, X, feature_cols)
                local_sv = shap_exp.local_values(instance_df)
                fig_wf = plot_shap_waterfall(local_sv, instance_idx=0)
                st.pyplot(fig_wf)

                shap_top = shap_exp.top_features(
                    instance_df, n=cfg["thresholds"]["shap_lime_top_n"]
                )
                st.markdown("**Top features (SHAP)**")
                for rank, feat in enumerate(shap_top, 1):
                    st.write(f"{rank}. {feat}")
            except Exception as exc:
                st.warning(f"SHAP failed: {exc}")
                shap_top = []

    # Agreement check
    if shap_top and lime_top:
        st.markdown("---")
        st.subheader("SHAP / LIME Agreement")
        agreement = compare_shap_lime(
            shap_top,
            lime_top,
            min_agreement=cfg["thresholds"]["shap_lime_agreement_min"],
        )
        if agreement["disagreement"]:
            st.error(
                f"Disagreement detected — only {agreement['agreement_count']} shared features. "
                f"Shared: {agreement['shared_features']}"
            )
        else:
            st.success(
                f"Methods agree — {agreement['agreement_count']} shared features: "
                f"{agreement['shared_features']}"
            )

    # Action plan
    st.markdown("---")
    st.subheader("Action Plan")
    if st.button("Generate Action Plan"):
        sv = st.session_state.get("_sv")
        proxy_feats = st.session_state.get("_proxy_feats", [])
        X_sample = st.session_state.get("_X_sample", X)

        if sv is None:
            st.warning("Open the Global Explanations tab first to compute SHAP values.")
        else:
            with st.spinner("Building recommendations..."):
                try:
                    plan = build_action_plan(proxy_feats, sv, X_sample)
                except Exception as exc:
                    st.error(f"Recommendation engine error: {exc}")
                    plan = []

            if plan:
                for rec in plan:
                    badge = ":red[REMOVE]" if rec["action"] == "REMOVE" else ":orange[TRANSFORM]"
                    st.markdown(f"**{badge}** `{rec['feature']}` — {rec['reason']}")
            else:
                st.success("No actions recommended. The model appears fair and well-calibrated.")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Configure the Streamlit page and orchestrate tab rendering."""
    st.set_page_config(
        page_title="MEEA — Model Explainability & Ethics Analyzer",
        layout="wide",
        page_icon=":mag:",
    )
    st.title("Model Explainability & Ethics Analyzer (MEEA)")

    cfg = _load_config()

    with st.sidebar:
        # --- Upload section: saves files to the shared directories ---
        st.header("Add Artifacts")
        model_file = st.file_uploader("Model (.pkl / .joblib)", type=["pkl", "joblib"])
        if model_file is not None:
            dest = _MODELS_DIR / model_file.name
            dest.write_bytes(model_file.getvalue())
            st.success(f"Saved to models/{model_file.name}")
            logger.info(f"User uploaded model saved to {dest}")

        dataset_file = st.file_uploader("Dataset (.csv)", type=["csv"])
        if dataset_file is not None:
            dest = _DATA_RAW_DIR / dataset_file.name
            dest.write_bytes(dataset_file.getvalue())
            st.success(f"Saved to data/raw/{dataset_file.name}")
            logger.info(f"User uploaded dataset saved to {dest}")

        st.divider()

        # --- Selectors: unified view of everything in models/ and data/raw/ ---
        models_map = _available_models()
        datasets_map = _available_datasets()

        if not models_map:
            st.error("No models found. Run `make setup` or `make setup-local` first.")
            st.stop()
        if not datasets_map:
            st.error("No datasets found. Run `make setup` or `make setup-local` first.")
            st.stop()

        st.header("Select Artifacts")
        selected_model_stem = st.selectbox(
            "Model",
            list(models_map.keys()),
            format_func=lambda n: n.replace("_", " ").title(),
        )
        selected_dataset_name = st.selectbox("Dataset", list(datasets_map.keys()))

    try:
        model = _load_model(str(models_map[selected_model_stem]))
        df = _load_dataset(str(datasets_map[selected_dataset_name]))
    except Exception as exc:
        st.error(f"Failed to load selected artifacts: {exc}")
        st.stop()

    target_col = cfg["data"]["target_column"]
    feature_cols = [c for c in cfg["data"]["features"] if c in df.columns]

    if not feature_cols:
        st.error(f"None of the expected features found in dataset. Expected: {cfg['data']['features']}")
        st.stop()

    X = df[feature_cols]
    y = df[target_col] if target_col in df.columns else None

    tab_global, tab_whatif = st.tabs(["Global Explanations", "What-If Sandbox"])

    with tab_global:
        _render_global_tab(model, X, y, feature_cols, cfg)

    with tab_whatif:
        _render_whatif_tab(model, X, feature_cols, cfg)


if __name__ == "__main__":
    main()
