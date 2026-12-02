# ML Practice Projects

This repository contains all the machine learning practice projects I am working on. Each project lives in its own folder with its code/notebooks and a dedicated documentation file summarizing what was built, the experimental outcomes, and the reasoning behind the chosen algorithms, hyperparameters, and decision thresholds.

> This README serves as a living tracker and will be updated with key statistics and outcomes as each new ML project is completed or iterated on.

---

## Projects Summary

| # | Project | Task Type | Dataset Size & Target | Best Baseline | Final Chosen Model & Threshold | Key Validation Stats | Documentation |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | [Credit Risk 2.0](./Credit_RIsk2.0/) | Binary Classification | `32,581` rows, `12` cols (`78.18%` non-default / `21.82%` default) | XGBoost (`F1: 0.8300`, `Acc: 93.48%`) | XGBoost (`scale_pos_weight=5`, threshold `0.40`) | **Recall:** `83.64%` \| **Precision:** `70.34%` \| **F1:** `0.7642` *(test eval pending)* | [Credit_RIsk2.0/README.md](./Credit_RIsk2.0/README.md) |

---

## Project Stats Breakdown

### 1. Credit Risk 2.0 ([`Credit_RIsk2.0/`](./Credit_RIsk2.0/))
- **Notebook:** [`CreditRisk.ipynb`](./Credit_RIsk2.0/CreditRisk.ipynb)
- **Project Notes:** [`Credit_RIsk2.0/README.md`](./Credit_RIsk2.0/README.md)
- **Dataset:** Kaggle `laotse/credit-risk-dataset` — `32,581` samples, `11` input features (`20` features after encoding), binary target `loan_status` (`0`: `78.18%`, `1`: `21.82%`).
- **Splits:** `20,851` train / `5,213` validation / `6,517` held-out test (stratified).
- **Models Evaluated (9):** XGBoost, Random Forest, Gradient Boosting, Decision Tree, SVM, AdaBoost, KNN, Naive Bayes, Logistic Regression.
- **Validation Benchmark Winner:** Default XGBoost (`Accuracy: 0.9348`, `Precision: 0.9618`, `Recall: 0.7300`, `F1: 0.8300`).
- **Final Tuned Configuration:** `XGBClassifier(scale_pos_weight=5)` at probability threshold `0.40` — prioritized default recall over raw F1 to reduce costly false negatives:
  - **Recall:** `0.8364` (`83.6%` of defaults caught, up from `73.0%`)
  - **Precision:** `0.7034` (`70.3%`)
  - **F1-Score:** `0.7642`
- **Status:** Validation tuning complete; final held-out test set evaluation pending.
