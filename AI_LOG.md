# AI Usage Log

## Entry 1 — Task 1: Data Cleaning
- **Tool:** ChatGPT
- **Purpose:** Identify and fix a whitespace-cleaning issue in `prep.py`.
- **Assistance:** Helped diagnose why string columns were not being stripped correctly and suggested applying `.str.strip()` to the columns.
- **Verification:** Ran `python prep.py data/customers.csv`.
- **Result:** 621 raw rows, 600 clean rows, 26.3% churn rate and 31 missing speed values.

## Entry 2 — Task 2: Churn Prediction
- **Tool:** ChatGPT
- **Purpose:** Review the machine-learning pipeline.
- **Assistance:** Reviewed preprocessing, stratified splitting, model evaluation, cross-validation and leakage checks.
- **Verification:** Ran `python train.py`.
- **Result:** Generated model metrics and group performance reports.

## Entry 3 — Task 2: Model Evaluation
- **Tool:** ChatGPT
- **Purpose:** Understand model performance.
- **Assistance:** Helped interpret accuracy, precision, recall, F1-score and confusion matrices.
- **Verification:** Checked the generated `out/metrics.json` and `MODEL_CARD.md`.

## Entry 4 — Task 3: Ticket Classification
- **Tool:** ChatGPT
- **Purpose:** Review text classification and prediction behavior.
- **Assistance:** Reviewed text cleaning, TF-IDF, Multinomial Naive Bayes and confidence-based human review.
- **Verification:** Evaluated the model and tested two sample ticket descriptions.
- **Result:** 60 test rows, accuracy 0.967 and macro F1 0.963.

## Entry 5 — Task 4: Automated Testing
- **Tool:** ChatGPT
- **Purpose:** Diagnose pytest import and test execution issues.
- **Assistance:** Suggested running pytest as a Python module.
- **Verification:** Ran `python -m pytest -v`.
- **Result:** All 18 tests passed.

## Entry 6 — Task 4: Bug Documentation and CI
- **Tool:** ChatGPT
- **Purpose:** Review bug documentation and continuous integration configuration.
- **Assistance:** Checked the six documented bug fixes and reviewed `.github/workflows/tests.yml`.
- **Verification:** Inspected the workflow file and confirmed that it installs dependencies and runs pytest.
- **Result:** Workflow file is present; a successful GitHub Actions run is still to be verified.