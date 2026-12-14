import pandas as pd
import pytest
import ml_utils
import prep
import tickets
import train
from sklearn.dummy import DummyClassifier

@pytest.fixture(scope="module")
def customers():
    return prep.clean_customers(prep.load_raw("data/customers.csv"))

def test_clean_customers_row_count(customers):
    assert len(customers) == 600

def test_threshold_equal_counts_as_churn():
    assert ml_utils.apply_threshold([0.5]) == [1]

def test_clean_text():
    assert tickets.clean_text("Net NOT working!!") == "net not working"

def test_baseline_model(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    model = train.DummyClassifier(strategy="most_frequent") if hasattr(train, "DummyClassifier") else DummyClassifier(strategy="most_frequent")
    pipe = train.build_pipeline(model).fit(X_train, y_train)
    assert train.evaluate(pipe, X_test, y_test)["accuracy"] == 0.733

def test_encode_labels_normalizes():
    assert ml_utils.encode_labels(["Yes", " no ", "YES", "No"]) == [1, 0, 1, 0]

def test_encode_labels_rejects_unknown():
    with pytest.raises(KeyError):
        ml_utils.encode_labels(["maybe"])

def test_threshold_below_and_above():
    assert ml_utils.apply_threshold([0.2, 0.71]) == [0, 1]

def test_confusion_counts():
    assert ml_utils.confusion_counts([1,0,1,1,0,0,1,0], [1,0,0,1,1,0,0,0]) == (3,1,2,2)

def test_precision_recall_zero_denominators():
    assert ml_utils.precision_recall([1,1,0], [0,0,0]) == (0.0, 0.0)

def test_f1_harmonic_mean():
    assert ml_utils.f1(1.0, 0.5) == 0.667
    assert ml_utils.f1(0, 0) == 0.0

def test_load_raw_preserves_strings(tmp_path):
    p = tmp_path / "sample.csv"
    p.write_text("a,b\n 01 ,\n", encoding="utf-8")
    df = prep.load_raw(p)
    assert df.iloc[0,0] == " 01 "

def test_clean_does_not_mutate_input():
    raw = pd.DataFrame({"customer_id":["x"], "area":["a"], "area_type":["rural"],
      "plan":[" PLUS "], "monthly_fee":["Rs 699"], "tenure_months":["2"],
      "avg_speed_mbps":[""], "outages_last_3m":["0"], "support_calls_last_3m":["0"],
      "late_payments_last_6m":["0"], "payment_mode":["UPI"], "final_bill_raised":["No"],
      "churned":["No"]})
    before = raw.copy(deep=True)
    prep.clean_customers(raw)
    pd.testing.assert_frame_equal(raw, before)

def test_churn_rate_by_sorted():
    df = pd.DataFrame({"g":["B","A","B","A"], "churned":[1,0,0,1]})
    result = prep.churn_rate_by(df, "g")
    assert list(result.index) == ["A","B"]
    assert list(result.values) == [50.0,50.0]

def test_split_data_sizes(customers):
    Xtr, Xte, ytr, yte = train.split_data(customers)
    assert len(Xtr) == 450 and len(Xte) == 150

def test_group_report_values():
    result = train.group_report([1,0,0,1,1], [1,1,0,0,1], ["B","A","A","B","B"])
    assert list(result.index) == ["A","B"]
    assert result.loc["A","recall"] == 0.0

def test_ticket_cleaning_examples():
    assert tickets.clean_text("Bill: Rs.1,250??") == "bill rs 1 250"

def test_ticket_model_predictions_shape():
    model = tickets.build_text_model()
    assert len(model.steps) == 2
    assert model.steps[1][0] == "nb"

def test_tickets_main_usage(capsys):
    assert tickets.main([]) == 1
    assert "Usage:" in capsys.readouterr().err
