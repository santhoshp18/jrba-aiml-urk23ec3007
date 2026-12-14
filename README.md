# \# JRBA AI/ML Developer Assessment

# 

# \[!\[Tests](https://github.com/santhoshp18/jrba-aiml-urk23ec3007/actions/workflows/tests.yml/badge.svg)](https://github.com/santhoshp18/jrba-aiml-urk23ec3007/actions/workflows/tests.yml)

# 

# \*\*Student:\*\* SANTHOSH P  

# \*\*Register number:\*\* URK23EC3007  

# \*\*College code:\*\* 777

# 

# \## Setup

# 

# Requirements: Python 3.10–3.13.

# 

# Create and activate a virtual environment on Windows:

# 

# ```bash

# python -m venv .venv

# .venv\\Scripts\\activate

# pip install -r requirements.txt

# ```

# 

# The official CSV files are included in the `data/` directory.

# 

# \## Required commands

# 

# \### Task 1: Data cleaning and EDA

# 

# ```bash

# python prep.py data/customers.csv

# ```

# 

# Generates `out/customers\_clean.csv` and `out/eda.png`.

# 

# \### Task 2: Customer churn prediction

# 

# ```bash

# python train.py

# ```

# 

# Compares churn models, evaluates fairness and demonstrates data leakage. Generates `out/metrics.json`.

# 

# \### Task 3: Support ticket classification

# 

# ```bash

# python tickets.py "Net not working since morning"

# ```

# 

# Classifies a support ticket and reports prediction confidence.

# 

# \### Task 4: Automated testing

# 

# ```bash

# python -m pytest -v

# ```

# 

# Runs the automated test suite.

# 

# \## Project structure

# 

# \- `prep.py` — Data cleaning and exploratory analysis

# \- `train.py` — Customer churn prediction

# \- `tickets.py` — Support ticket classification

# \- `ml\_utils.py` — Shared machine learning utilities

# \- `tests/` — Automated tests

# \- `data/` — Official input datasets

# \- `out/` — Generated output files

# \- `.github/workflows/` — GitHub Actions CI configuration

# \- `AI\_LOG.md` — AI usage record

# \- `BUGS.md` — Bug fix documentation

# \- `MODEL\_CARD.md` — Model documentation

# \- `REPORT.md` — Assessment report

# 

# \*\*Repository name:\*\* `jrba-aiml-urk23ec3007`

