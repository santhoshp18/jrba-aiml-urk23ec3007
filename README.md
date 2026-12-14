# JRBA AI/ML Developer Assessment

**Student:** SANTHOSH P  
**Register number:** URK23EC3007  
**College code:** 777

## Setup
Use Python 3.10–3.13. From this repository's top folder:

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Place the official, unchanged CSV files in `data/`. They are included here.

## Required commands

| Command | Purpose |
|---|---|
| `python prep.py` | Clean customer data; write `out/customers_clean.csv` and `out/eda.png` |
| `python train.py` | Compare churn models, evaluate fairness and leakage; write `out/metrics.json` |
| `python tickets.py "Net not working since morning"` | Train the ticket model and classify the supplied text |

Run automated tests with `python -m pytest -v`.

Repository name required by the assessment: `jrba-aiml-urk23ec3007`.
