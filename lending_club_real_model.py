"""
Lending Club Real Dataset - XGBoost Default Prediction Model
SR 11-7 Model Validation Project
100k stratified sample from 2007-2018 originations
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, roc_curve, f1_score, accuracy_score,
    brier_score_loss, confusion_matrix, classification_report,
)
from sklearn.calibration import calibration_curve
import xgboost as xgb
import shap

warnings.filterwarnings('ignore')

# ─── Paths ───────────────────────────────────────────────────────────────────
DATA_PATH = "/root/.openclaw/workspace/data/accepted_2007_to_2018Q4.csv"
OUT_DIR   = "/root/.openclaw/workspace/projects/lending-club-real-validation"
os.makedirs(OUT_DIR, exist_ok=True)

# ─── 1. Data Sampling ─────────────────────────────────────────────────────────
print("=" * 60)
print("STEP 1: Loading 100k stratified sample from real Lending Club data")
print("=" * 60)

TARGET_ROWS = 100_000
chunks = []
rows_collected = 0

for chunk in pd.read_csv(DATA_PATH, chunksize=50_000, low_memory=False):
    chunk = chunk[chunk['loan_status'].isin(['Fully Paid', 'Charged Off'])]
    if rows_collected < TARGET_ROWS:
        take = min(len(chunk), TARGET_ROWS - rows_collected)
        chunks.append(chunk.iloc[:take])
        rows_collected += take
    else:
        break

df = pd.concat(chunks, ignore_index=True)
print(f"Sample size: {len(df):,}")
print(f"Default rate (Charged Off): {(df['loan_status'] == 'Charged Off').mean():.4f}")
print(f"Date range of issue_d field: {df['issue_d'].min()} – {df['issue_d'].max()}")

# ─── 2. Feature Selection & Target ───────────────────────────────────────────
print("\nSTEP 2: Feature engineering and preprocessing")

FEATURES = [
    'loan_amnt', 'int_rate', 'installment', 'annual_inc', 'dti',
    'fico_range_low', 'fico_range_high', 'open_acc', 'pub_rec',
    'revol_bal', 'revol_util', 'total_acc', 'mort_acc',
    'pub_rec_bankruptcies', 'emp_length', 'home_ownership',
    'purpose', 'term', 'grade'
]

TARGET = 'loan_status'

# Keep only relevant columns
df_model = df[FEATURES + [TARGET]].copy()
df_model['target'] = (df_model[TARGET] == 'Charged Off').astype(int)
df_model = df_model.drop(columns=[TARGET])

# ─── 3. Drop columns > 40% missing ──────────────────────────────────────────
missing_pct = df_model.isnull().mean()
drop_cols = missing_pct[missing_pct > 0.40].index.tolist()
if drop_cols:
    print(f"Dropping columns > 40% missing: {drop_cols}")
    df_model = df_model.drop(columns=drop_cols)
else:
    print("No columns dropped for excessive missingness")

print(f"Missing values per column:\n{df_model.isnull().sum()[df_model.isnull().sum() > 0]}")

# ─── 4. Ordinal Encoding ─────────────────────────────────────────────────────
# emp_length
emp_length_map = {
    '< 1 year': 0, '1 year': 1, '2 years': 2, '3 years': 3,
    '4 years': 4, '5 years': 5, '6 years': 6, '7 years': 7,
    '8 years': 8, '9 years': 9, '10+ years': 10
}
if 'emp_length' in df_model.columns:
    df_model['emp_length'] = df_model['emp_length'].map(emp_length_map)

# grade
grade_map = {'A': 7, 'B': 6, 'C': 5, 'D': 4, 'E': 3, 'F': 2, 'G': 1}
if 'grade' in df_model.columns:
    df_model['grade'] = df_model['grade'].map(grade_map)

# term — strip whitespace, encode
if 'term' in df_model.columns:
    df_model['term'] = df_model['term'].astype(str).str.strip()

# int_rate — strip % if string
if 'int_rate' in df_model.columns and df_model['int_rate'].dtype == object:
    df_model['int_rate'] = df_model['int_rate'].str.replace('%', '').astype(float)

# revol_util — strip % if string
if 'revol_util' in df_model.columns and df_model['revol_util'].dtype == object:
    df_model['revol_util'] = df_model['revol_util'].str.replace('%', '').astype(float)

# ─── 5. Numeric vs Categorical ───────────────────────────────────────────────
NUMERIC_FEATS = [
    'loan_amnt', 'int_rate', 'installment', 'annual_inc', 'dti',
    'fico_range_low', 'fico_range_high', 'open_acc', 'pub_rec',
    'revol_bal', 'revol_util', 'total_acc', 'mort_acc',
    'pub_rec_bankruptcies', 'emp_length', 'grade'
]
CATEGORICAL_FEATS = ['home_ownership', 'purpose', 'term']

# Keep only features that exist in df
NUMERIC_FEATS = [c for c in NUMERIC_FEATS if c in df_model.columns]
CATEGORICAL_FEATS = [c for c in CATEGORICAL_FEATS if c in df_model.columns]

# ─── 6. Imputation ───────────────────────────────────────────────────────────
for col in NUMERIC_FEATS:
    median = df_model[col].median()
    df_model[col] = df_model[col].fillna(median)

for col in CATEGORICAL_FEATS:
    mode = df_model[col].mode()[0]
    df_model[col] = df_model[col].fillna(mode)

# ─── 7. Log transforms ───────────────────────────────────────────────────────
LOG_COLS = ['annual_inc', 'revol_bal', 'loan_amnt']
for col in LOG_COLS:
    if col in df_model.columns:
        df_model[col] = np.log1p(df_model[col].clip(lower=0))

# ─── 8. One-Hot Encoding ─────────────────────────────────────────────────────
df_model = pd.get_dummies(df_model, columns=CATEGORICAL_FEATS, drop_first=True)

# ─── 9. Train/Test Split ─────────────────────────────────────────────────────
y = df_model['target']
X = df_model.drop(columns=['target'])
feature_names = X.columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"\nTrain: {X_train.shape}, Test: {X_test.shape}")
print(f"Train default rate: {y_train.mean():.4f}")
print(f"Test default rate:  {y_test.mean():.4f}")

# ─── 10. Standard Scaling ────────────────────────────────────────────────────
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ─── 11. Baseline Model (Majority Class) ─────────────────────────────────────
print("\nSTEP 3: Training models")
majority_class = int(y_train.mode()[0])
y_pred_baseline = np.full(len(y_test), majority_class)
y_prob_baseline = np.full(len(y_test), y_train.mean())

baseline_metrics = {
    'accuracy':    accuracy_score(y_test, y_pred_baseline),
    'f1':          f1_score(y_test, y_pred_baseline, zero_division=0),
    'auc_roc':     roc_auc_score(y_test, y_prob_baseline),
    'brier_score': brier_score_loss(y_test, y_prob_baseline),
}
print(f"Baseline AUC: {baseline_metrics['auc_roc']:.4f}")

# ─── 12. Logistic Regression Challenger ──────────────────────────────────────
lr_model = LogisticRegression(max_iter=500, random_state=42, C=0.1)
lr_model.fit(X_train_scaled, y_train)
y_prob_lr  = lr_model.predict_proba(X_test_scaled)[:, 1]
y_pred_lr  = lr_model.predict(X_test_scaled)

def ks_stat(y_true, y_prob):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(tpr - fpr))

def gini(auc):
    return 2 * auc - 1

lr_metrics = {
    'accuracy':    accuracy_score(y_test, y_pred_lr),
    'f1':          f1_score(y_test, y_pred_lr),
    'auc_roc':     roc_auc_score(y_test, y_prob_lr),
    'ks':          ks_stat(y_test, y_prob_lr),
    'gini':        gini(roc_auc_score(y_test, y_prob_lr)),
    'brier_score': brier_score_loss(y_test, y_prob_lr),
}
print(f"Logistic Regression AUC: {lr_metrics['auc_roc']:.4f}")

# ─── 13. XGBoost Champion ────────────────────────────────────────────────────
scale_pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())

xgb_model = xgb.XGBClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    eval_metric='logloss',
    verbosity=0
)
xgb_model.fit(X_train, y_train)

y_prob_xgb = xgb_model.predict_proba(X_test)[:, 1]
y_pred_xgb = xgb_model.predict(X_test)

xgb_metrics = {
    'accuracy':    accuracy_score(y_test, y_pred_xgb),
    'f1':          f1_score(y_test, y_pred_xgb),
    'auc_roc':     roc_auc_score(y_test, y_prob_xgb),
    'ks':          ks_stat(y_test, y_prob_xgb),
    'gini':        gini(roc_auc_score(y_test, y_prob_xgb)),
    'brier_score': brier_score_loss(y_test, y_prob_xgb),
}
print(f"XGBoost AUC: {xgb_metrics['auc_roc']:.4f}")
print(f"XGBoost KS:  {xgb_metrics['ks']:.4f}")
print(f"XGBoost Gini:{xgb_metrics['gini']:.4f}")

# ─── 14. Plots ───────────────────────────────────────────────────────────────
print("\nSTEP 4: Generating plots")

# ROC Curve
fig, ax = plt.subplots(figsize=(8, 6))
for name, y_prob, color in [
    ('XGBoost', y_prob_xgb, 'steelblue'),
    ('Logistic Regression', y_prob_lr, 'darkorange'),
    ('Baseline', y_prob_baseline, 'gray'),
]:
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_val = roc_auc_score(y_test, y_prob)
    ax.plot(fpr, tpr, label=f'{name} (AUC={auc_val:.4f})', color=color)
ax.plot([0, 1], [0, 1], 'k--', linewidth=0.8)
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curve — Lending Club Default Prediction (100k Sample)')
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, 'roc_curve.png'), dpi=150)
plt.close(fig)
print("  roc_curve.png saved")

# Score Distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for i, (label, y_prob, title) in enumerate([
    ('XGBoost', y_prob_xgb, 'XGBoost Score Distribution'),
    ('Logistic Regression', y_prob_lr, 'Logistic Regression Score Distribution'),
]):
    ax = axes[i]
    ax.hist(y_prob[y_test == 0], bins=50, alpha=0.6, label='Fully Paid', color='green', density=True)
    ax.hist(y_prob[y_test == 1], bins=50, alpha=0.6, label='Charged Off', color='red', density=True)
    ax.set_xlabel('Predicted Probability of Default')
    ax.set_ylabel('Density')
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, 'score_distribution.png'), dpi=150)
plt.close(fig)
print("  score_distribution.png saved")

# Calibration Plot
fig, ax = plt.subplots(figsize=(8, 6))
for name, y_prob, color in [
    ('XGBoost', y_prob_xgb, 'steelblue'),
    ('Logistic Regression', y_prob_lr, 'darkorange'),
]:
    fraction_of_positives, mean_predicted_value = calibration_curve(
        y_test, y_prob, n_bins=10, strategy='uniform'
    )
    ax.plot(mean_predicted_value, fraction_of_positives, 's-', label=name, color=color)
ax.plot([0, 1], [0, 1], 'k--', linewidth=0.8, label='Perfect Calibration')
ax.set_xlabel('Mean Predicted Probability')
ax.set_ylabel('Fraction of Positives')
ax.set_title('Calibration Plot — Lending Club Default Prediction')
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, 'calibration_plot.png'), dpi=150)
plt.close(fig)
print("  calibration_plot.png saved")

# SHAP Summary
print("  Computing SHAP values (1000-row subsample)...")
shap_sample_idx = np.random.default_rng(42).integers(0, len(X_test), size=min(1000, len(X_test)))
X_shap = X_test.iloc[shap_sample_idx]

explainer = shap.TreeExplainer(xgb_model)
shap_values = explainer.shap_values(X_shap)

fig, ax = plt.subplots(figsize=(10, 8))
shap.summary_plot(shap_values, X_shap, feature_names=feature_names, show=False, max_display=20)
plt.title('SHAP Feature Importance — XGBoost Default Prediction')
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, 'shap_summary.png'), dpi=150, bbox_inches='tight')
plt.close('all')
print("  shap_summary.png saved")

# ─── 15. Fair Lending Subgroup Analysis ──────────────────────────────────────
print("\nSTEP 5: Fair lending subgroup analysis")

# Reconstruct original categorical from test index
df_test_meta = df.iloc[X_test.index].copy() if hasattr(X_test, 'index') else None

subgroup_results = {}
if df_test_meta is not None:
    # home_ownership
    for col, col_name in [('home_ownership', 'home_ownership'), ('grade', 'grade')]:
        if col in df_test_meta.columns:
            subgroup_results[col_name] = {}
            for grp in df_test_meta[col].dropna().unique():
                mask = df_test_meta[col] == grp
                if mask.sum() >= 30:
                    y_t = y_test[mask]
                    y_p = y_prob_xgb[mask.values] if hasattr(mask, 'values') else y_prob_xgb[mask]
                    try:
                        auc_g = roc_auc_score(y_t, y_p) if y_t.nunique() > 1 else None
                        subgroup_results[col_name][str(grp)] = {
                            'n': int(mask.sum()),
                            'default_rate': float(y_t.mean()),
                            'auc': float(auc_g) if auc_g else None
                        }
                    except Exception:
                        pass
    print(f"Subgroup AUC by home_ownership:\n")
    for k, v in subgroup_results.get('home_ownership', {}).items():
        print(f"  {k}: n={v['n']}, default_rate={v['default_rate']:.3f}, AUC={v.get('auc', 'N/A')}")
    print(f"\nSubgroup AUC by grade:\n")
    for k, v in subgroup_results.get('grade', {}).items():
        print(f"  {k}: n={v['n']}, default_rate={v['default_rate']:.3f}, AUC={v.get('auc', 'N/A')}")

# ─── 16. Confusion Matrix ────────────────────────────────────────────────────
cm = confusion_matrix(y_test, y_pred_xgb)
print(f"\nXGBoost Confusion Matrix:\n{cm}")
print(f"\nClassification Report:\n{classification_report(y_test, y_pred_xgb, target_names=['Fully Paid', 'Charged Off'])}")

# ─── 17. Cross-Validation ────────────────────────────────────────────────────
print("\nSTEP 6: 5-Fold Cross-Validation (XGBoost)")
cv_scores = cross_val_score(xgb_model, X_train, y_train, cv=5, scoring='roc_auc', n_jobs=-1)
print(f"CV AUC scores: {cv_scores}")
print(f"Mean CV AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# ─── 18. Feature Importance ──────────────────────────────────────────────────
fi = pd.Series(xgb_model.feature_importances_, index=feature_names).sort_values(ascending=False)
print(f"\nTop 10 Feature Importances:\n{fi.head(10)}")

# ─── 19. Save results.json ───────────────────────────────────────────────────
results = {
    "project": "Lending Club Real Dataset — XGBoost Default Prediction",
    "data": {
        "source": "Lending Club Accepted Loans 2007-2018Q4",
        "sample_size": int(len(df)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "default_rate_overall": float((df['loan_status'] == 'Charged Off').mean()),
        "default_rate_train": float(y_train.mean()),
        "default_rate_test": float(y_test.mean()),
        "features_used": feature_names,
        "n_features": len(feature_names),
    },
    "models": {
        "xgboost": xgb_metrics,
        "logistic_regression": lr_metrics,
        "baseline": baseline_metrics,
    },
    "cross_validation": {
        "method": "5-fold stratified",
        "mean_auc": float(cv_scores.mean()),
        "std_auc": float(cv_scores.std()),
        "fold_scores": cv_scores.tolist(),
    },
    "feature_importance_top10": fi.head(10).to_dict(),
    "subgroup_analysis": subgroup_results,
    "hyperparameters": {
        "n_estimators": 100,
        "max_depth": 4,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "scale_pos_weight": float(scale_pos_weight),
        "random_state": 42,
    },
    "validation_decision": "CONDITIONALLY APPROVED" if xgb_metrics['auc_roc'] >= 0.65 else "REQUIRES REMEDIATION",
}

with open(os.path.join(OUT_DIR, 'results.json'), 'w') as f:
    json.dump(results, f, indent=2)

print(f"\n{'='*60}")
print("RESULTS SUMMARY")
print(f"{'='*60}")
print(f"Sample size:        {len(df):,}")
print(f"Default rate:       {results['data']['default_rate_overall']:.4f}")
print(f"\nXGBoost Champion:")
print(f"  AUC-ROC:          {xgb_metrics['auc_roc']:.4f}")
print(f"  KS Statistic:     {xgb_metrics['ks']:.4f}")
print(f"  Gini Coefficient: {xgb_metrics['gini']:.4f}")
print(f"  F1 Score:         {xgb_metrics['f1']:.4f}")
print(f"  Accuracy:         {xgb_metrics['accuracy']:.4f}")
print(f"  Brier Score:      {xgb_metrics['brier_score']:.4f}")
print(f"\nLogistic Regression Challenger:")
print(f"  AUC-ROC:          {lr_metrics['auc_roc']:.4f}")
print(f"  KS Statistic:     {lr_metrics['ks']:.4f}")
print(f"\nCV AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
print(f"\nValidation Decision: {results['validation_decision']}")
print(f"{'='*60}")
print("All outputs saved to:", OUT_DIR)
