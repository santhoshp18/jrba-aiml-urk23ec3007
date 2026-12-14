# Bug Fix Record

| # | Function | What goes wrong | Cause in the code | Fix | How I found it |
|---|---|---|---|---|---|
| 1 | encode_labels | Mixed case/spaces cause KeyError | Raw values used as dictionary keys | Strip and lowercase before lookup | Test `["Yes", " no "]` |
| 2 | split_and_scale | Test rows influence scaling | Scaler fitted before splitting | Split first; fit scaler on training rows only | Compare training mean after transform |
| 3 | apply_threshold | Exact threshold incorrectly predicts 0 | Uses `>` rather than `>=` | Use `>=` | Test probability 0.5 |
| 4 | confusion_counts | FP and FN are swapped | Incorrect branch assignments | Map actual 0/predicted 1 to FP and actual 1/predicted 0 to FN | Known confusion-count example |
| 5 | precision_recall | Zero denominator raises ZeroDivisionError | No denominator guard | Return 0.0 when denominator is zero | All-negative prediction test |
| 6 | f1 | Arithmetic mean returned instead of harmonic mean | Wrong formula | Use `2*P*R/(P+R)` | Check 1.0 and 0.5 gives 0.667 |
