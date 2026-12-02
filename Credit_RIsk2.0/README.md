# Credit Risk Prediction (`Credit_RIsk2.0`)

**Notebook:** [`CreditRisk.ipynb`](./CreditRisk.ipynb)  
**Dataset:** [`laotse/credit-risk-dataset`](https://www.kaggle.com/datasets/laotse/credit-risk-dataset) (`credit_risk_dataset.csv`)

---

## 1. What Was Done

### Dataset & Problem Framing
- Loaded `32,581` loan records with `12` columns (`11` features + binary target `loan_status`).
- Target distribution is moderately imbalanced:
  - **Non-default (`0`):** `78.18%`
  - **Default (`1`):** `21.82%` (approx. `3.58:1` negative-to-positive ratio)
- Identified missing values in two numerical columns: `person_emp_length` (`2.75%`) and `loan_int_rate` (`9.56%`).

### Splitting & Leakage-Free Preprocessing
- **Train / Test Split:** Stratified `80/20` split (`26,064` train / `6,517` test, `random_state=42`).
- **Train / Validation Split:** Stratified `80/20` split of the training set (`20,851` train / `5,213` validation, with `4,076` non-defaults and `1,137` defaults in validation).
- **Missing Value Imputation:** Applied median imputation fit strictly on `X_train` (`person_emp_length` and `loan_int_rate`) and reused those training medians for `X_test` to avoid data leakage.
- **Feature Encoding & Scaling (`20` final features):**
  - `OrdinalEncoder` for `loan_grade` following risk order `A → G`.
  - `OneHotEncoder(handle_unknown='ignore')` for nominal columns (`person_home_ownership`, `loan_intent`, `cb_person_default_on_file`).
  - `StandardScaler` fit on training numerical features and applied to test numerical features (needed for scale-sensitive baselines like Logistic Regression, KNN, and SVM).

### Modeling & Tuning Workflow
1. Benchmarked **9 classification algorithms** on `(X_tr, y_tr)` and evaluated on `X_val`, ranked by **F1-Score** rather than accuracy due to class imbalance.
2. Ran `RandomizedSearchCV` (`n_iter=15`, `cv=3`, scoring=`f1`) on `XGBClassifier`.
3. Explored cost-sensitive learning via `scale_pos_weight` sweeps (`[1, 2, 3, 3.5, 4]` and `[5, 6, 8, 10]`) and probability decision-threshold sweeps (`[0.50, 0.40, 0.30, 0.20, 0.15]`).
4. Combined `scale_pos_weight=5` with a `0.40` decision threshold for the final model configuration.

---

## 2. Outcome & Key Results

### Baseline Model Comparison (Validation Set, `n = 5,213`)

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **XGBoost** | **0.9348** | 0.9618 | 0.7300 | **0.8300** |
| **Random Forest** | 0.9309 | **0.9755** | 0.7010 | 0.8158 |
| **Gradient Boosting** | 0.9263 | 0.9477 | 0.7010 | 0.8059 |
| **Decision Tree** | 0.8882 | 0.7347 | **0.7625** | 0.7484 |
| **SVM** | 0.9073 | 0.9258 | 0.6253 | 0.7465 |
| **AdaBoost** | 0.8839 | 0.8072 | 0.6148 | 0.6980 |
| **KNN** | 0.8834 | 0.8395 | 0.5752 | 0.6827 |
| **Naive Bayes** | 0.7980 | 0.5287 | 0.6799 | 0.5948 |
| **Logistic Regression** | 0.8510 | 0.7406 | 0.4872 | 0.5878 |

### Tuning & Threshold Experiments (XGBoost on Validation Set)

- **`RandomizedSearchCV` (F1-optimized):** Best params (`n_estimators=100`, `max_depth=7`, `learning_rate=0.1`, `subsample=0.8`, `colsample_bytree=0.7`, `scale_pos_weight=1`) scored **`0.8214` F1** (`0.97` precision, `0.71` recall) — slightly worse than default XGBoost (`0.8300` F1, `0.73` recall).
- **`scale_pos_weight` Sweep (`threshold = 0.50`):**
  - `weight=1`: Recall `0.7300`, Precision `0.9618`, F1 `0.8300`
  - `weight=3.5`: Recall `0.7819`, Precision `0.8491`, F1 `0.8141`
  - `weight=4`: Recall `0.7924`, Precision `0.8073`, F1 `0.7998`
  - `weight=5`: Recall `0.8004`, Precision `0.7906`, F1 `0.7955`
  - `weight=8`: Recall `0.8303`, Precision `0.6993`, F1 `0.7591`
  - `weight=10`: Recall `0.8434`, Precision `0.6591`, F1 `0.7400`
- **Threshold Sweep (`scale_pos_weight = 4`):**
  - `0.40`: Recall `0.8162`, Precision `0.7250`, F1 `0.7679`
  - `0.30`: Recall `0.8584`, Precision `0.6173`, F1 `0.7182`
  - `0.20`: Recall `0.8989`, Precision `0.5151`, F1 `0.6549`
  - `0.15`: Recall `0.9235`, Precision `0.4634`, F1 `0.6171`

### Final Selected Configuration Outcome (Validation Set)
- **Model:** `XGBClassifier(scale_pos_weight=5, random_state=42, eval_metric='logloss')`
- **Decision Threshold:** `0.40`
- **Recall:** **`0.8364`** (`83.6%` of actual defaults caught, up `+10.6` percentage points over base XGBoost)
- **Precision:** **`0.7034`** (`70.3%`)
- **F1-Score:** **`0.7642`**
- **Note:** All metrics above are from `X_val` (`5,213` samples); final evaluation on the held-out `X_test_final` (`6,517` samples) has not yet been run in the notebook.

---

## 3. Why These Algorithms & Thresholds Were Chosen

1. **Why XGBoost over the other 8 models:**
   - **Strongest overall performance:** Achieved the highest F1 (`0.8300`) and accuracy (`93.48%`) in the baseline benchmark.
   - **Fits tabular financial interactions:** Linear and distance-based baselines (`Logistic Regression` at `0.5878` F1, `KNN` at `0.6827` F1) struggled because default risk depends on non-linear combinations (e.g., `loan_percent_income`, `loan_int_rate`, `loan_grade`, and `person_income`).
   - **Better default capture than bagging/other boosting:** Outperformed `Random Forest` (`0.8158` F1, `0.7010` recall) and `Gradient Boosting` (`0.8059` F1, `0.7010` recall) while exposing `scale_pos_weight` directly for class-imbalance tuning.

2. **Why `RandomizedSearchCV` results were set aside:**
   - Optimizing for balanced F1 over `scale_pos_weight` values `[1, 2, 3]` converged back to `scale_pos_weight=1`, yielding lower recall (`71%`) and lower F1 (`0.8214`) than default XGBoost (`73%` recall, `0.8300` F1).

3. **Why `scale_pos_weight = 5` and decision threshold `0.40` were chosen:**
   - **Asymmetric cost of credit errors:** In lending, a **False Negative** (approving a borrower who defaults) incurs direct principal loss, whereas a **False Positive** (flagging a creditworthy applicant) only triggers manual review or lost interest. Catching `73%` of defaults with base XGBoost left `27%` of defaults unflagged.
   - **Balancing Recall vs. Precision:** Pushing the probability threshold down to `0.30`–`0.15` (at `weight=4`) caught `85.8%`–`92.3%` of defaults, but precision fell sharply to `46.3%`–`61.7%` (nearly half of flagged loans would be false alarms). Similarly, relying on extreme weights alone (`weight=8`–`10` at threshold `0.50`) dropped precision below `70%` (`69.9%` and `65.9%`).
   - **The sweet spot (`weight=5`, threshold `0.40`):** Slightly exceeding the natural class ratio (~`3.5:1`) during training (`scale_pos_weight=5`) and lowering the decision boundary moderately to `0.40` caught **`83.64%` of defaults** while keeping precision above `70%` (`70.34%`) and `F1 = 0.7642` — strictly outperforming `scale_pos_weight=8` (`0.8303` recall, `0.6993` precision, `0.7591` F1) across every metric.
