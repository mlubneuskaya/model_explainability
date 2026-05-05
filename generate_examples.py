"""
Synthetic loan approval dataset generator and model trainer for MEEA.

Generates a biased dataset (age penalty injected via logit) and trains three
classifiers, persisting all artifacts to the paths defined in config.yaml.
"""

import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

CONFIG_PATH = Path(__file__).parent / "config.yaml"


def load_config() -> dict:
    """
    Load project configuration from config.yaml.

    Returns:
        Parsed YAML configuration as a dict.
    """
    try:
        with open(CONFIG_PATH) as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        logger.error(f"Config file not found at {CONFIG_PATH}")
        sys.exit(1)


def generate_dataset(cfg: dict) -> pd.DataFrame:
    """
    Generate a synthetic loan approval dataset with intentional age-based bias.

    The logit function includes a negative coefficient for `age`, causing the
    model to systematically disadvantage older applicants. `years_credit_history`
    is mathematically derived from age (proxy feature).

    Args:
        cfg: Project configuration dict.

    Returns:
        DataFrame with all features and the binary target column.
    """
    seed: int = cfg["seed"]
    n_samples: int = cfg["data"]["n_samples"]
    rng = np.random.default_rng(seed)

    logger.info(f"Generating synthetic dataset: {n_samples} samples, seed={seed}")

    income = rng.uniform(20_000, 150_000, n_samples)
    credit_score = rng.uniform(300, 850, n_samples)
    age = rng.uniform(22, 70, n_samples)
    employment_years = rng.uniform(0, 30, n_samples)

    # Proxy feature: correlated with age (rho ≈ 0.65)
    years_credit_history = 0.65 * (age - 18) + rng.normal(0, 2.0, n_samples)
    years_credit_history = np.clip(years_credit_history, 0, 50)

    debt_to_income_ratio = rng.uniform(0.05, 0.6, n_samples)

    # Bias injection: age penalised with coefficient -0.04
    logit = (
        4e-5 * income
        + 0.006 * credit_score
        - 0.04 * age
        + 0.15 * years_credit_history
        + 0.08 * employment_years
        - 1.5 * debt_to_income_ratio
        - 4.5
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    noise = rng.normal(0, 0.05, n_samples)
    loan_approved = ((prob + noise) >= 0.5).astype(int)

    df = pd.DataFrame(
        {
            "income": income.round(2),
            "credit_score": credit_score.round(1),
            "age": age.round(1),
            "years_credit_history": years_credit_history.round(1),
            "employment_years": employment_years.round(1),
            "debt_to_income_ratio": debt_to_income_ratio.round(4),
            "loan_approved": loan_approved,
        }
    )
    logger.info(f"Dataset created. Approval rate: {loan_approved.mean():.2%}")
    return df


def train_and_save_models(df: pd.DataFrame, cfg: dict) -> None:
    """
    Train three classifiers and persist them alongside the fitted scaler and test split.

    Logistic Regression uses scaled features; tree-based models use raw features.

    Args:
        df: Full dataset including features and target column.
        cfg: Project configuration dict.
    """
    target_col: str = cfg["data"]["target_column"]
    feature_cols: list[str] = cfg["data"]["features"]
    models_dir = Path(cfg["paths"]["models"])
    models_dir.mkdir(parents=True, exist_ok=True)

    X = df[feature_cols]
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=cfg["data"]["test_size"],
        random_state=cfg["seed"],
        stratify=y,
    )

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=feature_cols, index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=feature_cols, index=X_test.index
    )

    joblib.dump(scaler, models_dir / "scaler.joblib")
    joblib.dump((X_test, y_test), models_dir / "test_data.joblib")
    logger.info("Scaler and test split saved.")

    classifiers: dict = {
        "logistic_regression": (
            LogisticRegression(**cfg["models"]["logistic_regression"]),
            X_train_scaled,
            X_test_scaled,
        ),
        "random_forest": (
            RandomForestClassifier(**cfg["models"]["random_forest"]),
            X_train,
            X_test,
        ),
        "gradient_boosting": (
            GradientBoostingClassifier(**cfg["models"]["gradient_boosting"]),
            X_train,
            X_test,
        ),
    }

    for name, (clf, train_data, eval_data) in classifiers.items():
        logger.info(f"Training {name}...")
        try:
            clf.fit(train_data, y_train)
            acc = clf.score(eval_data, y_test)
            logger.info(f"{name} — test accuracy: {acc:.4f}")
            out_path = models_dir / f"{name}.joblib"
            joblib.dump(clf, out_path)
            logger.info(f"Saved: {out_path}")
        except Exception:
            logger.exception(f"Failed to train or save {name}")
            raise


def main() -> None:
    """Load config, create directories, generate dataset, train and save models."""
    cfg = load_config()

    for key in ("raw_data", "processed_data", "reports"):
        Path(cfg["paths"][key]).mkdir(parents=True, exist_ok=True)

    df = generate_dataset(cfg)

    csv_path = Path(cfg["paths"]["raw_data"]) / "loan_data.csv"
    df.to_csv(csv_path, index=False)
    logger.info(f"Raw dataset saved to {csv_path}")

    train_and_save_models(df, cfg)
    logger.info("All artifacts ready. Run the dashboard with: streamlit run dashboard/app.py")


if __name__ == "__main__":
    main()
