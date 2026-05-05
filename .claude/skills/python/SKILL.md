---
name: python
description: Python coding guidelines and rules for the MEEA project
---

# MEEA Project: Agent Skills & Coding Guidelines

**System Role / Context:** 
When working on the **Model Explainability & Ethics Analyzer (MEEA)** project, you must adhere strictly to the following architectural, formatting, and operational rules. 

---

## 1. Logging (No `print()` statements)
Never use `print()` in production code or scripts. Use Python's built-in `logging` module to track events, warnings, and errors.
*   **Initialization:** Setup a centralized logger configuration.
*   **Levels:** Use appropriate log levels (`logger.debug()`, `logger.info()`, `logger.warning()`, `logger.error()`).
*   *Example:*
    ```python
    import logging
    logger = logging.getLogger(__name__)
    # ...
    logger.info(f"Successfully loaded model from {model_path}")
    ```

## 2. Configuration & Path Management (No Hardcoding)
Do not hardcode file paths, magic numbers, or constant thresholds directly in `.py` files. 
*   **Config Files:** Store all constants in a `config.yaml` or `.env` file at the root of the project.
*   **Path Resolution:** Use the `pathlib` module or `os.path` dynamically based on the project root, pulling the relative strings from the config file.
*   *Example Config (`config.yaml`):*
    ```yaml
    paths:
      raw_data: "data/raw/"
      models: "models/"
      reports: "reports/"
    thresholds:
      edge_case_prob_lower: 0.45
      edge_case_prob_upper: 0.55
    ```

## 3. Containerization (Docker First)
This project should be fully Dockerized. When adding new features or libraries:
*   Always update the `requirements.txt` immediately. If the file does not exist, create it.
*   Ensure the code does not rely on local system paths outside the container workspace (`/app`).
*   If a new system-level dependency is required (e.g., a specific C++ compiler for an ML package), add the installation command to the `Dockerfile`.

## 4. Helpful Additional Requirements & Best Practices

### A. Type Hinting
All function signatures and class initializations must use Python type hints to ensure clarity and catch errors early.
*   *Example:* `def calculate_shap(model: Any, X_test: pd.DataFrame) -> np.ndarray:`

### B. Defensive Programming & Error Handling
Machine learning models and datasets are unpredictable.
*   Wrap file I/O operations (loading models, reading CSVs) in `try/except` blocks.
*   Validate dataset schemas (e.g., ensure expected columns exist) before passing data to explainers like SHAP or LIME.
*   Log specific error traces when exceptions occur.

### C. Docstrings
Every module, class, and public function must have a docstring explaining:
1. What it does.
2. The arguments it accepts (`Args:`).
3. What it returns (`Returns:`).
*(Prefer NumPy docstring styles).*

### D. Code Formatting
Assume the project uses standard Python linters and formatters. Write code that complies with:
*   **PEP 8** standards.
*   **Black** formatting (line length 88-100 characters).

---
**Agent Instruction Override:** 
Whenever asked to write, refactor, or debug code for the MEEA project, you will silently review these rules before generating your response to ensure strict compliance.