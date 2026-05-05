**System Role:** You are an expert Machine Learning Engineer and AI Ethicist specializing in model explainability and algorithmic fairness.

**Task:** Create a comprehensive Python project named "Model Explainability & Ethics Analyzer (MEEA)". The purpose of this project is to audit a given machine learning model by explaining its decisions, analyzing edge cases, and identifying potentially unethical or biased features. 

**Project Structure:**
Generate the necessary Python scripts and file structure according to this layout:
*   `data/raw/` and `data/processed/`
*   `models/` (Saved pre-trained models)
*   `src/explainers.py` (SHAP and LIME wrappers)
*   `src/visualizer.py` (Plotting functions)
*   `src/ethics_auditor.py` (Bias and proxy detection)
*   `src/edge_cases.py` (High-error and boundary case logic)
*   `src/recommender.py` (Actionable feature recommendations)
*   `dashboard/app.py` (Streamlit interface)
*   `generate_examples.py` (Synthetic data and model generator)
*   `requirements.txt`
*   `Dockerfile` and `docker-compose.yml`

**Functional Requirements:**

1.  **Synthetic Data & Model Generation:** Write `generate_examples.py` to create a synthetic 'Loan Approval' dataset (1500 rows). Enforce a random seed (e.g., 42) for strict reproducibility. Include base features (Income, Credit Score), a "Protected Attribute" (Age), and a "Proxy Feature" (Years of Credit History, mathematically correlated to Age). The target variable must use a logit function that intentionally penalizes older individuals (injecting bias for the Ethics Auditor to find). Save the data to `data/raw/`. Train 3 models (Logistic Regression, Random Forest, Gradient Boosting) on this data and save them to `models/`.
2.  **Explainability Calculation:** Implement functions to calculate both SHAP and LIME values for a given model. Create a function that compares the top 5 features identified by both methods for a specific prediction and flags it if they disagree significantly.
3.  **Visualizations:** Create functions to generate SHAP global summary plots (beeswarm), local waterfall plots, and interaction dependence plots.
4.  **Edge Case Analysis:** Implement logic to filter a dataset and identify "High-Confidence Errors" (model is certain but wrong) and "Boundary Cases" (probabilities between 0.49 and 0.51).
5.  **Ethics Audit:** Build a module that accepts a list of "protected attributes". It must calculate proxy correlations (how closely non-protected features correlate with protected ones) and evaluate disparate impact across demographic groups.
6.  **Recommendation Engine:** Create rule-based logic that suggests removing features (if they are proxies with high SHAP importance) or transforming features (based on non-linear dependence plot behavior).
7.  **Streamlit Dashboard:** Write the `app.py` script to create an interactive web dashboard. It must include:
    *   File uploaders for a model (`.pkl` or `.joblib`) and dataset (`.csv`).
    *   A tab for Global Explanations (Summary plots, proxy heatmaps).
    *   A "What-If" Sandbox tab with sliders/inputs for dataset features, allowing real-time updates to LIME probabilities and SHAP waterfall plots.
    *   A button to generate an Action Plan based on the Recommendation Engine.

**Output:** Provide the complete Python code for each module, the generation script, the `requirements.txt`, Docker configuration files, and brief comments explaining how the components interact.