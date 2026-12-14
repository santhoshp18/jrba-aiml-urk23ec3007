# AI-assisted (ChatGPT), checked against the assessment specification.
import json
from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

NUMERIC = ["tenure_months", "monthly_fee", "avg_speed_mbps", "outages_last_3m",
           "support_calls_last_3m", "late_payments_last_6m"]
CATEGORICAL = ["plan", "payment_mode"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "churned"

def split_data(df, features=FEATURES):
    return train_test_split(df[features], df[TARGET], test_size=0.25,
                            stratify=df[TARGET], random_state=42)

def build_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL):
    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")),
                             ("scaler", StandardScaler())])
    categorical_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                 ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    prep = ColumnTransformer([("num", numeric_pipe, numeric),
                              ("cat", categorical_pipe, categorical)])
    return Pipeline([("preprocess", prep), ("model", model)])

def evaluate(pipe, X_test, y_test):
    pred = pipe.predict(X_test)
    return {"accuracy": round(accuracy_score(y_test, pred), 3),
            "precision": round(precision_score(y_test, pred, zero_division=0), 3),
            "recall": round(recall_score(y_test, pred, zero_division=0), 3),
            "f1": round(f1_score(y_test, pred, zero_division=0), 3),
            "confusion": confusion_matrix(y_test, pred, labels=[0, 1]).tolist()}

def group_report(y_true, y_pred, groups):
    frame = pd.DataFrame({"actual": list(y_true), "pred": list(y_pred),
                          "group": list(groups)})
    rows = []
    for name, part in frame.groupby("group", sort=True):
        positives = int((part.actual == 1).sum())
        tp = int(((part.actual == 1) & (part.pred == 1)).sum())
        rows.append({"group": name, "customers": len(part),
                     "actual_churn_pct": round(part.actual.mean()*100, 1),
                     "predicted_churn_pct": round(part.pred.mean()*100, 1),
                     "recall": round(tp/positives, 3) if positives else 0.0})
    return pd.DataFrame(rows).set_index("group")

def main():
    from prep import load_raw, clean_customers
    df = clean_customers(load_raw("data/customers.csv"))
    X_train, X_test, y_train, y_test = split_data(df)
    models = {
        "baseline": DummyClassifier(strategy="most_frequent"),
        "logistic": LogisticRegression(max_iter=1000),
        "logistic_balanced": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    }
    results = {}
    fitted = {}
    for name, estimator in models.items():
        pipe = build_pipeline(estimator).fit(X_train, y_train)
        fitted[name] = pipe
        results[name] = evaluate(pipe, X_test, y_test)
        print(f"{name}: {results[name]}")
    cv = cross_val_score(build_pipeline(models["logistic_balanced"]), X_train, y_train,
                         cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
                         scoring="f1")
    print(f"Train/test rows: {len(X_train)} and {len(X_test)}")
    print(f"logistic_balanced 5-fold CV F1: {cv.mean():.3f} ± {cv.std():.3f}")
    groups = df.loc[X_test.index, "area_type"]
    print("Group report (logistic_balanced):")
    print(group_report(y_test, fitted["logistic_balanced"].predict(X_test), groups))
    leakage_features = FEATURES + ["final_bill_raised"]
    Xtr, Xte, ytr, yte = train_test_split(df[leakage_features], df[TARGET],
        test_size=0.25, stratify=df[TARGET], random_state=42)
    leak_pipe = build_pipeline(LogisticRegression(max_iter=1000),
        numeric=NUMERIC, categorical=CATEGORICAL + ["final_bill_raised"]).fit(Xtr, ytr)
    results["leakage"] = evaluate(leak_pipe, Xte, yte)
    print(f"leakage: {results['leakage']}")
    Path("out").mkdir(exist_ok=True)
    Path("out/metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results

if __name__ == "__main__":
    main()
