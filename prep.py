# AI-assisted (ChatGPT), checked against the assessment specification.
import sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

COLUMNS = ["customer_id", "area", "area_type", "plan", "monthly_fee",
           "tenure_months", "avg_speed_mbps", "outages_last_3m",
           "support_calls_last_3m", "late_payments_last_6m",
           "payment_mode", "final_bill_raised", "churned"]

def load_raw(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)

def clean_customers(raw):
    df = raw.copy(deep=True)
    df = df.apply(lambda col: col.str.strip())
    for col in ("plan", "area_type"):
        df[col] = df[col].str.title()
    df["monthly_fee"] = (df["monthly_fee"].str.replace("Rs", "", regex=False)
                         .str.replace(",", "", regex=False).str.strip())
    df["monthly_fee"] = pd.to_numeric(df["monthly_fee"], errors="coerce")
    churn = df["churned"].str.lower().map({"yes": 1, "no": 0})
    df = df.loc[churn.notna()].copy()
    df["churned"] = churn.loc[df.index].astype(int)
    df = df.drop_duplicates(subset="customer_id", keep="first").copy()
    tenure = pd.to_numeric(df["tenure_months"], errors="coerce")
    df = df.loc[tenure.ge(1)].copy()
    df["tenure_months"] = tenure.loc[df.index].astype(int)
    df["avg_speed_mbps"] = pd.to_numeric(df["avg_speed_mbps"], errors="coerce")
    for col in ("outages_last_3m", "support_calls_last_3m", "late_payments_last_6m"):
        df[col] = pd.to_numeric(df[col], errors="raise").astype(int)
    df["monthly_fee"] = df["monthly_fee"].astype(int)
    return df[COLUMNS].reset_index(drop=True)

def churn_rate_by(df, column):
    return (df.groupby(column, sort=True)["churned"].mean().mul(100).round(1))

def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    path = argv[0] if argv else "data/customers.csv"
    raw = load_raw(path)
    clean = clean_customers(raw)
    Path("out").mkdir(exist_ok=True)
    clean.to_csv("out/customers_clean.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, col, title in zip(axes, ["payment_mode", "support_calls_last_3m"],
                              ["Churn by payment mode", "Churn by support calls"]):
        rates = churn_rate_by(clean, col)
        rates.plot(kind="bar", ax=ax)
        ax.set_title(title); ax.set_ylabel("Churn (%)"); ax.set_xlabel(col)
        ax.tick_params(axis="x", rotation=30)
    fig.tight_layout(); fig.savefig("out/eda.png", dpi=150); plt.close(fig)
    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {len(clean)}")
    print(f"Churn rate: {clean['churned'].mean()*100:.1f}%")
    print(f"Missing avg_speed_mbps: {clean['avg_speed_mbps'].isna().sum()}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
