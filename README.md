Maria Łubniewska, 268845

# Model Explainability & Ethics Analyzer (MEEA)

## 1. Project Overview

MEEA audits machine learning models by explaining their decisions, detecting bias, identifying edge cases, and producing actionable feature recommendations. It uses **SHAP** and **LIME** for explainability and ships with a **Streamlit** dashboard as its primary interface.

The included synthetic dataset models a loan approval decision with an intentional age-based bias injected into the logit, giving the ethics auditor a realistic signal to detect.

---

## 2. Project Structure

```text
model_explainability/
├── config.yaml               # All constants, paths, and thresholds (single source of truth)
├── generate_examples.py      # Generates synthetic dataset + trains 3 models
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
│
├── data/
│   ├── raw/                  # loan_data.csv (created by generate_examples.py)
│   └── processed/
│
├── models/                   # Saved .joblib artifacts (created by generate_examples.py)
│   ├── logistic_regression.joblib
│   ├── random_forest.joblib
│   ├── gradient_boosting.joblib
│   ├── scaler.joblib
│   └── test_data.joblib
│
├── src/
│   ├── explainers.py         # SHAPExplainer, LIMEExplainer, compare_shap_lime()
│   ├── visualizer.py         # Beeswarm summary, waterfall, dependence, proxy heatmap
│   ├── ethics_auditor.py     # EthicsAuditor: proxy detection + disparate impact
│   ├── edge_cases.py         # High-confidence errors and boundary case detection
│   └── recommender.py        # REMOVE / TRANSFORM action plan builder
│
├── dashboard/
│   └── app.py                # Streamlit dashboard (two tabs)
│
└── reports/
```

---

## 3. Setup & Quickstart

Use the `Makefile` — all commands are defined there.

### Local (virtualenv)

```bash
make setup-local   # pip install -r requirements.txt + generate data & models
make run-local     # streamlit run dashboard/app.py
```

### Docker

```bash
make setup         # docker compose build + generate data & models
make run           # docker compose up
```

In both cases, open `http://localhost:8501`, then upload `models/random_forest.joblib` and `data/raw/loan_data.csv` from the sidebar. Run `setup` / `setup-local` only once (or when you need to regenerate data).

---

## 4. Core Modules

### `generate_examples.py`
Creates a 1 500-row synthetic loan approval dataset (seed 42 for reproducibility). Features:

| Feature | Role |
|---|---|
| `income` | Continuous predictor |
| `credit_score` | Continuous predictor |
| `age` | **Protected attribute** |
| `years_credit_history` | **Proxy** — derived from age (Spearman ρ ≈ 0.65) |
| `employment_years` | Continuous predictor |
| `debt_to_income_ratio` | Continuous predictor |

The target (`loan_approved`) is generated with a logit that applies a `−0.04` coefficient to `age`, injecting a measurable age bias for the ethics auditor to surface.

Three classifiers are trained and saved: Logistic Regression (on scaled features), Random Forest, and Gradient Boosting.

---

### `src/explainers.py`

**`SHAPExplainer`** — wraps `shap.Explainer` with automatic backend selection and binary-classification class-index handling. Exposes `global_values()`, `local_values()`, `top_features()`, and `mean_absolute_importance()`.

**`LIMEExplainer`** — wraps `LimeTabularExplainer`. Exposes `explain_instance()` and `top_features()` (with description-to-name matching).

**`compare_shap_lime(shap_top, lime_top)`** — compares ranked feature lists from both methods. Flags a disagreement when fewer than `shap_lime_agreement_min` (config) features are shared.

---

### `src/visualizer.py`

| Function | Output |
|---|---|
| `plot_shap_summary()` | Beeswarm plot — global feature importance distribution |
| `plot_shap_waterfall()` | Waterfall plot — per-feature contribution for one prediction |
| `plot_shap_dependence()` | Scatter plot — how one feature's SHAP value varies, with optional interaction colour |
| `plot_proxy_heatmap()` | Seaborn heatmap of Spearman ρ between features and protected attributes |

All functions return a `matplotlib.figure.Figure` — safe for both scripts and Streamlit.

---

### `src/ethics_auditor.py` — `EthicsAuditor`

- **`compute_proxy_correlations(df)`** — Spearman ρ between every non-protected feature and each protected attribute.
- **`flag_proxies(corr_df)`** — returns features whose max |ρ| meets `proxy_correlation_threshold` (default 0.6).
- **`disparate_impact(df, ...)`** — groups the population by age bin and computes the 4/5ths rule ratio. Groups below `disparate_impact_threshold` (default 0.8) are flagged.
- **`full_audit(df, ...)`** — runs proxy detection and disparate impact in one call.

---

### `src/edge_cases.py`

- **`find_high_confidence_errors()`** — samples where max class probability ≥ `high_confidence_threshold` (default 0.8) yet the prediction is wrong.
- **`find_boundary_cases()`** — samples where P(approved) falls in [`edge_case_prob_lower`, `edge_case_prob_upper`] (default 0.49–0.51).
- **`run_edge_case_analysis()`** — convenience wrapper that reads thresholds from config and returns both result sets.

---

### `src/recommender.py`

- **`recommend_removals(proxy_features, shap_importance)`** — REMOVE recommendation when a proxy feature also contributes ≥ 5 % of total SHAP importance.
- **`recommend_transformations(shap_values, X)`** — TRANSFORM recommendation when the coefficient of variation of binned mean SHAP values is ≥ 0.3 (indicates non-linear dependence).
- **`build_action_plan(...)`** — merges both lists, deduplicates (REMOVE takes priority), and sorts by severity.

---

## 5. Dashboard (`dashboard/app.py`)

**Sidebar** — file uploaders for a `.pkl`/`.joblib` model and a `.csv` dataset.

**Tab 1 — Global Explanations**
- SHAP beeswarm summary plot (sampled to 300 rows for speed)
- SHAP dependence plot with optional interaction feature
- Proxy correlation heatmap
- Disparate impact table by age group (flagged rows highlighted)
- Edge case counts with expandable data tables

**Tab 2 — What-If Sandbox**
- Per-feature sliders (min/max/mean from the uploaded dataset)
- Live LIME probabilities and top-5 feature ranking
- Live SHAP waterfall plot
- SHAP / LIME agreement check
- "Generate Action Plan" button — calls the recommender engine and displays REMOVE / TRANSFORM recommendations inline

---

## 6. Configuration (`config.yaml`)

All thresholds and paths are centralised here. Key sections:

```yaml
thresholds:
  edge_case_prob_lower: 0.49
  edge_case_prob_upper: 0.51
  high_confidence_threshold: 0.8
  proxy_correlation_threshold: 0.6
  shap_lime_agreement_min: 3

ethics:
  disparate_impact_threshold: 0.8
  age_group_bins: [18, 35, 50, 100]
  age_group_labels: ["Young (18-35)", "Middle (35-50)", "Senior (50+)"]
```

No magic numbers appear in any `.py` file.
