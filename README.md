# MV Assistant

An SR 11-7 compliant model validation framework for credit default prediction, built on the Lending Club 2007–2018 originations dataset.

## Overview

This framework validates an XGBoost default prediction model against a logistic regression challenger using a 100,000-loan stratified sample. It is designed to meet the Federal Reserve's SR 11-7 guidance on model risk management, covering discriminatory power, calibration, stability, and explainability testing.

## Metrics Implemented

| Metric | Purpose |
|--------|---------|
| **AUC-ROC** | Primary discrimination measure |
| **KS Statistic** | Maximum separation between default and non-default score distributions |
| **Gini Coefficient** | Normalized discrimination (2 × AUC − 1) |
| **PSI** | Population Stability Index — score distribution shift between development and monitoring periods using a temporal cutoff on  |
| **Brier Score** | Probabilistic calibration quality |
| **SHAP** | Feature-level explainability via TreeExplainer (SR 11-7 model transparency requirement) |

## Champion / Challenger Framework

XGBoost serves as the champion model. Logistic regression runs as the challenger. Both are evaluated on the same held-out test set with a stratified 80/20 split. Subgroup AUC is reported by  and credit  to support fair lending review.

## Persistent Validation Log

Every run writes a record to  (SQLite), capturing all metrics, PSI flag, temporal period bounds, and the full results JSON. This provides an audit trail across validation cycles.

## Known Gaps — Planned Future Work

- **Reject inference** — The Lending Club dataset contains only funded loans. Declined applicants are excluded, introducing survivorship bias that is not currently corrected.
- **Out-of-time validation** — The current train/test split is random rather than temporal. A true out-of-time holdout (post-origination period) is needed for full SR 11-7 defensibility.

## Requirements

See . Python 3.11+.
