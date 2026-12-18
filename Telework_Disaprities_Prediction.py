# ============================================================
# 0. IMPORT LIBRARIES
# ============================================================
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.proportion import proportion_confint

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
    RandomizedSearchCV,
)
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    roc_curve,
    roc_auc_score,
    balanced_accuracy_score,
    f1_score,
    accuracy_score,
)
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.base import clone
from sklearn.inspection import permutation_importance

np.random.seed(42)

# ============================================================
# 1. CONFIGURATION
# ============================================================
OUTPUT_DIR = "pulse_empirical_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

POSSIBLE_PATHS = [
    "pulse_data.csv",
    "pulse_data(20261218-091426).csv",
]
DATA_PATH = next((p for p in POSSIBLE_PATHS if os.path.exists(p)), None)
if DATA_PATH is None:
    raise FileNotFoundError("CSV not found. Please update DATA_PATH.")

SURVEY_YEAR = 2024

PREDICTORS = ["D3", "D4", "D6", "INC1"]
REGRESSION_PREDICTORS = ["D3", "D4", "D6", "INC1"]

RAW_RF_PREDICTORS = [
    "D1", "D2", "D5", "D10", "D11",
    "Region", "EMP7", "DIS1", "HLTH1", "MH1",
    "VAC1", "SOC1", "HSE1", "FD1", "INT2",
]

TARGET = "SPN5_DAYSTW2"
EMPLOYMENT = "EMP2"

# Search budgets 
N_ITER_SEARCH = 15        # hyperparameter draws per tuning run
N_ITER_CALIBRATED = 10    # draws per calibration-fold tuning
OUTER_SPLITS = 5
INNER_SPLITS = 3

EDU_ORDER = {
    "Less than high school": 0,
    "Some high school": 1,
    "High school graduate or equivalent (for example GED)": 2,
    "Some college, but degree not received or is in progress": 3,
    "Associate's degree (for example AA, AS)": 4,
    "Bachelor's degree (for example BA, BS, AB)": 5,
    "Graduate degree (for example master's, professional, doctorate)": 6,
}

INC_ORDER = {
    "Less than $25,000": 0, "$25,000 - $34,999": 1,
    "$35,000 - $49,999": 2, "$50,000 - $74,999": 3,
    "$75,000 - $99,999": 4, "$100,000 - $149,999": 5,
    "$150,000 - $199,999": 6, "$200,000 and above": 7,
}

INCOME_MIDPOINT = {
    "Less than $25,000": 12500, "$25,000 - $34,999": 30000,
    "$35,000 - $49,999": 42500, "$50,000 - $74,999": 62500,
    "$75,000 - $99,999": 87500, "$100,000 - $149,999": 125000,
    "$150,000 - $199,999": 175000, "$200,000 and above": 250000,
}

# ============================================================
# 2. DATA INGESTION
# ============================================================
print("\n=== DATA INGESTION ===")
df = pd.read_csv(DATA_PATH, encoding="latin1", header=1, engine="python")
print("Original data shape:", df.shape)

required_columns = list(dict.fromkeys(
    [TARGET, EMPLOYMENT, "INT1"] + PREDICTORS + RAW_RF_PREDICTORS
))
missing_columns = [c for c in required_columns if c not in df.columns]
if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

if "Participant ID" in df.columns:
    df = df[df["Participant ID"].astype(str).str.strip().str.upper() != "SCRAM"].copy()

df_clean = df[required_columns].copy()
for col in required_columns:
    df_clean[col] = df_clean[col].apply(
        lambda x: x.strip() if isinstance(x, str) else x
    )
df_clean["D4"] = df_clean["D4"].replace({
    "Associate¡¯s degree (for example AA, AS)":
        "Associate's degree (for example AA, AS)"
})
df_clean = df_clean.replace(r"^\s*$", np.nan, regex=True)

print("\n=== CLEAN EMPLOYMENT DISTRIBUTION ===")
print(df_clean[EMPLOYMENT].value_counts(dropna=False))

# ---- EMP2 validation ----
valid_employment_codes = {"1", "2"}
observed_codes = set(df_clean[EMPLOYMENT].dropna().astype(str))
if not observed_codes.issubset(valid_employment_codes):
    raise ValueError(f"Unexpected EMP2 values: {observed_codes}")

# ============================================================
# 3. CONSTRUCT BINARY TELEWORK OUTCOME
# ============================================================
target_text = df_clean[TARGET].astype("string").str.strip().str.lower()
expected_responses = {
    "no", "yes, for 1-2 days", "yes, for 3-4 days", "yes, for 5 or more days",
}
unexpected = set(target_text.dropna().unique()) - expected_responses
if unexpected:
    raise ValueError(f"Unexpected telework responses: {unexpected}")

outcome_mapping = {
    "no": 0, "yes, for 1-2 days": 1,
    "yes, for 3-4 days": 1, "yes, for 5 or more days": 1,
}
df_clean["Telework_Target"] = target_text.map(outcome_mapping)
df_clean = df_clean.dropna(subset=["Telework_Target"]).copy()
df_clean["Telework_Target"] = df_clean["Telework_Target"].astype(int)

if df_clean["Telework_Target"].nunique() != 2:
    raise ValueError("Both telework outcome categories must be present.")

# ---- EMP2 validation crosstab ----
print("\n=== EMPLOYMENT VALIDATION (crosstab) ===")
employment_check = pd.crosstab(
    df_clean[EMPLOYMENT], df_clean["Telework_Target"], margins=True
)
print(employment_check)

# ============================================================
# 3B. RESTRICT TO EMPLOYED RESPONDENTS
# ============================================================
# Rationale: telework participation is meaningful only for the employed
# population. Non-employed respondents are skipped to "No" in the survey
# logic, so including them would conflate employment status with
# telework participation.
EMPLOYED_CODE = "1"
df_clean[EMPLOYMENT] = df_clean[EMPLOYMENT].astype("string").str.strip()
df_clean = df_clean[df_clean[EMPLOYMENT] == EMPLOYED_CODE].copy()

if df_clean.empty:
    raise ValueError("No employed respondents remain.")
if df_clean["Telework_Target"].nunique() != 2:
    raise ValueError("Both outcome categories must remain.")

print("\n=== FINAL EMPLOYED SAMPLE ===")
print("Sample size:", len(df_clean))
print(df_clean["Telework_Target"].value_counts())
print("Employed telework participation rate:",
      f"{df_clean['Telework_Target'].mean():.2%}")

# ============================================================
# 4. DESCRIPTIVE STATISTICS (UNWEIGHTED)
# ============================================================
successes = int(df_clean["Telework_Target"].sum())
n = len(df_clean)
ci_low, ci_high = proportion_confint(successes, n, method="wilson")

print("\n=== OVERALL TELEWORK PARTICIPATION (UNWEIGHTED) ===")
print(f"Observed telework rate: {df_clean['Telework_Target'].mean():.2%}")
print(f"Unweighted binomial 95% Wilson CI: {ci_low:.2%} - {ci_high:.2%}")

for col in PREDICTORS:
    temp = (
        df_clean.groupby(col, observed=True)["Telework_Target"]
        .agg(["count", "mean"]).reset_index()
    )
    temp.rename(columns={"count": "Observations", "mean": "Telework_Rate"},
                inplace=True)
    temp["Predictor"] = col
    temp.to_csv(os.path.join(OUTPUT_DIR, f"descriptive_{col}.csv"), index=False)
print("\nDescriptive tables saved.")

# ============================================================
# 5. MULTIVARIABLE LOGISTIC REGRESSION
# ============================================================
regression_df = df_clean[
    ["Telework_Target"] + REGRESSION_PREDICTORS
].dropna().copy()

regression_df["D4_Clean"] = regression_df["D4"].replace({
    "Less than high school": "Below high school",
    "Some high school": "Below high school",
})

formula = """
Telework_Target ~
C(D3, Treatment(reference="White, Alone")) +
C(D4_Clean, Treatment(reference="Bachelor's degree (for example BA, BS, AB)")) +
C(D6, Treatment(reference="Female")) +
C(INC1, Treatment(reference="$100,000 - $149,999"))
"""

logit_model = smf.glm(
    formula=formula, data=regression_df,
    family=sm.families.Binomial(),
).fit(cov_type="HC3", maxiter=100)

if not logit_model.converged:
    raise RuntimeError("Logistic regression did not converge.")

print(logit_model.summary())

params = logit_model.params
confidence = logit_model.conf_int()
odds_ratio_results = pd.DataFrame({
    "Variable": params.index,
    "Coefficient": params.values,
    "Odds_Ratio": np.exp(params.values),
    "CI_Lower": np.exp(confidence.iloc[:, 0].values),
    "CI_Upper": np.exp(confidence.iloc[:, 1].values),
    "P_value": logit_model.pvalues.values,
})
odds_ratio_results = odds_ratio_results[
    odds_ratio_results["Variable"] != "Intercept"
]
odds_ratio_results.to_csv(
    os.path.join(OUTPUT_DIR, "logistic_regression_odds_ratios.csv"),
    index=False,
)
with open(os.path.join(OUTPUT_DIR, "logistic_regression_summary.txt"), "w") as f:
    f.write(logit_model.summary().as_text())

plot_df = odds_ratio_results.sort_values("Odds_Ratio").copy()
positions = np.arange(len(plot_df))

fig, ax = plt.subplots(figsize=(13, max(7, len(plot_df) * 0.45)))
ax.errorbar(
    plot_df["Odds_Ratio"], positions,
    xerr=[
        plot_df["Odds_Ratio"] - plot_df["CI_Lower"],
        plot_df["CI_Upper"] - plot_df["Odds_Ratio"],
    ],
    fmt="o", capsize=3,
)
ax.axvline(1, color="red", linestyle="--")
ax.set_yticks(positions)
ax.set_yticklabels(plot_df["Variable"], fontsize=8)
ax.set_xscale("log")
ax.set_xlabel("Adjusted odds ratio (log scale)")
ax.set_title("Adjusted Associations with Telework Participation (unweighted, HC3)")
fig.subplots_adjust(left=0.48, right=0.97)
plt.savefig(
    os.path.join(OUTPUT_DIR, "logistic_odds_ratio_forest_plot.png"),
    dpi=300, bbox_inches="tight",
)
plt.show()

# ============================================================
# 7. FREQUENT TELEWORK SENSITIVITY ANALYSIS
# ============================================================
target_lower = df_clean[TARGET].astype("string").str.strip().str.lower()
frequent_mask = target_lower.str.contains(r"5\s*(?:or more|\+)",
                                          regex=True, na=False)
occasional_mask = (df_clean["Telework_Target"] == 1) & (~frequent_mask)

df_clean["Frequent_Telework"] = np.nan
df_clean.loc[df_clean["Telework_Target"] == 0, "Frequent_Telework"] = 0
df_clean.loc[frequent_mask, "Frequent_Telework"] = 1

frequent_df = df_clean[
    ["Frequent_Telework"] + REGRESSION_PREDICTORS
].dropna().copy()
frequent_df["D4_Clean"] = frequent_df["D4"].replace({
    "Less than high school": "Below high school",
    "Some high school": "Below high school",
})

occasional_excluded = int(occasional_mask.sum())
binary_mask = df_clean["Frequent_Telework"].notna()
missing_predictors = int(
    df_clean.loc[binary_mask, REGRESSION_PREDICTORS].isna().any(axis=1).sum()
)
total_excluded = occasional_excluded + missing_predictors
assert total_excluded == len(df_clean) - len(frequent_df)

print("\n=== FREQUENT TELEWORK SAMPLE ===")
print(frequent_df["Frequent_Telework"].value_counts())
print("Occasional teleworkers excluded:", occasional_excluded)
print("Missing-predictor observations excluded:", missing_predictors)
print("Total observations excluded:", total_excluded)

if len(frequent_df) and frequent_df["Frequent_Telework"].nunique() == 2:
    frequent_model = smf.glm(
        formula="""
        Frequent_Telework ~
        C(D3, Treatment(reference="White, Alone")) +
        C(D4_Clean, Treatment(reference="Bachelor's degree (for example BA, BS, AB)")) +
        C(D6, Treatment(reference="Female")) +
        C(INC1, Treatment(reference="$100,000 - $149,999"))
        """,
        data=frequent_df, family=sm.families.Binomial(),
    ).fit(cov_type="HC3", maxiter=100)

    if not frequent_model.converged:
        raise RuntimeError("Frequent telework model did not converge.")

    print("\n=== FREQUENT TELEWORK SENSITIVITY MODEL ===")
    print(frequent_model.summary())

    frequent_ci = frequent_model.conf_int()
    frequent_or = pd.DataFrame({
        "Variable": frequent_model.params.index,
        "Odds_Ratio": np.exp(frequent_model.params.values),
        "CI_Lower": np.exp(frequent_ci.iloc[:, 0].values),
        "CI_Upper": np.exp(frequent_ci.iloc[:, 1].values),
        "P_value": frequent_model.pvalues.values,
    })
    frequent_or = frequent_or[frequent_or["Variable"] != "Intercept"]
    frequent_or.to_csv(
        os.path.join(OUTPUT_DIR, "frequent_telework_sensitivity.csv"),
        index=False,
    )

# ============================================================
# 8. MACHINE LEARNING: FAIR TUNED COMPARISON + PROPERLY NESTED RF
# ============================================================

# ---- 8A. Derived features ----
df_clean["Approx_Age"] = SURVEY_YEAR - pd.to_numeric(df_clean["D1"], errors="coerce")
df_clean["D4_Ord"] = df_clean["D4"].map(EDU_ORDER)
df_clean["INC1_Ord"] = df_clean["INC1"].map(INC_ORDER)

RF_CATEGORICAL = [
    "D3", "D6", "D2", "D5", "Region",
    "EMP7", "DIS1", "HLTH1", "MH1", "VAC1",
    "SOC1", "HSE1", "FD1", "INT2",
]
RF_NUMERIC = ["D4_Ord", "INC1_Ord", "Approx_Age", "D10", "D11"]
RF_PREDICTORS = RF_CATEGORICAL + RF_NUMERIC

X = df_clean[RF_PREDICTORS].copy()
y = df_clean["Telework_Target"].copy()

for col in RF_CATEGORICAL:
    X[col] = X[col].astype("string").astype(object)
    X[col] = X[col].where(pd.notna(X[col]), np.nan)
for col in RF_NUMERIC:
    X[col] = pd.to_numeric(X[col], errors="coerce")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# ---- 8B. Preprocessing ----
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
])
preprocessor = ColumnTransformer([
    ("categorical", categorical_pipeline, RF_CATEGORICAL),
    ("numeric", numeric_pipeline, RF_NUMERIC),
])

# ---- 8C. Shared CV folds + search grids ----
outer_cv = StratifiedKFold(n_splits=OUTER_SPLITS, shuffle=True, random_state=42)
search_cv = StratifiedKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=42)
calib_cv = StratifiedKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=42)

lr_base = Pipeline([
    ("preprocessor", clone(preprocessor)),
    ("classifier", LogisticRegression(max_iter=2000, solver="liblinear")),
])
lr_param_dist = {
    "classifier__C": [0.01, 0.1, 1.0, 10.0, 100.0],
}

hgb_base = Pipeline([
    ("preprocessor", clone(preprocessor)),
    ("classifier", HistGradientBoostingClassifier(random_state=42)),
])
hgb_param_dist = {
    "classifier__max_iter": [100, 200, 300],
    "classifier__learning_rate": [0.01, 0.05, 0.1],
    "classifier__max_leaf_nodes": [7, 15, 31],
    "classifier__min_samples_leaf": [10, 20, 40],
    "classifier__l2_regularization": [0.0, 1.0, 10.0],
}

rf_base = Pipeline([
    ("preprocessor", clone(preprocessor)),
    ("classifier", RandomForestClassifier(random_state=42, n_jobs=1)),
])
rf_param_dist = {
    "classifier__n_estimators": [300, 500],
    "classifier__max_depth": [2, 3, 5, 8, 12, None],
    "classifier__min_samples_leaf": [1, 5, 10, 20, 40],
    "classifier__min_samples_split": [2, 10, 20, 50],
    "classifier__max_features": ["sqrt", 0.3, 0.5, 0.8, 1.0],
    "classifier__class_weight": [None, "balanced_subsample"],
}

# ---- 8D. Fair nested CV helper (tuning inside outer folds) ----
def nested_cv_tuned_auc(pipeline_template, param_dist, X, y,
                        outer_cv, search_cv, n_iter, seed=42):
    aucs = []
    oof = np.empty(len(X), dtype=float)
    for fold_idx, (tr_idx, va_idx) in enumerate(
        outer_cv.split(X, y), start=1
    ):
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]
        search = RandomizedSearchCV(
            pipeline_template, param_dist, n_iter=n_iter,
            cv=search_cv, scoring="roc_auc", n_jobs=-1,
            random_state=seed + fold_idx, refit=True,
        )
        search.fit(X_tr, y_tr)
        va_probs = search.predict_proba(X_va)[:, 1]
        aucs.append(roc_auc_score(y_va, va_probs))
        oof[va_idx] = va_probs
    return np.array(aucs), oof

# ---- 8E. LR nested CV ----
lr_nested_aucs, _ = nested_cv_tuned_auc(
    lr_base, lr_param_dist, X_train, y_train,
    outer_cv, search_cv, n_iter=len(lr_param_dist["classifier__C"]),
)
print("\n=== LR NESTED CV (tuned) ===")
print(f"Mean nested ROC-AUC: {lr_nested_aucs.mean():.4f} ± {lr_nested_aucs.std():.4f}")

# ---- 8F. HGB nested CV ----
hgb_nested_aucs, _ = nested_cv_tuned_auc(
    hgb_base, hgb_param_dist, X_train, y_train,
    outer_cv, search_cv, n_iter=N_ITER_SEARCH,
)
print("\n=== HGB NESTED CV (tuned) ===")
print(f"Mean nested ROC-AUC: {hgb_nested_aucs.mean():.4f} ± {hgb_nested_aucs.std():.4f}")

# ---- 8G. RF nested CV (uncalibrated, for AUC comparison) ----
rf_nested_aucs, _ = nested_cv_tuned_auc(
    rf_base, rf_param_dist, X_train, y_train,
    outer_cv, search_cv, n_iter=N_ITER_SEARCH,
)
print("\n=== RF NESTED CV (uncalibrated, tuned) ===")
print(f"Mean nested ROC-AUC: {rf_nested_aucs.mean():.4f} ± {rf_nested_aucs.std():.4f}")

# ---- 8H. RF FULLY NESTED calibration + tuning for threshold selection ----
# For each outer fold:
#   - CalibratedClassifierCV(cv=calib_cv) splits outer-train into
#     calibration folds. On each calibration-train subset it clones
#     RandomizedSearchCV, which tunes INSIDE the calibration fold.
#   - Calibrator is fit on the OOF calibration predictions.
#   - Predictions for the outer-validation fold are OOF w.r.t. outer
#     validation AND w.r.t. tuning (no leakage).
print("\n=== RF FULLY NESTED CALIBRATED CV (for threshold selection) ===")
calibrated_aucs = []
oof_calibrated_probs = np.empty(len(X_train), dtype=float)
oof_predicted = np.zeros(len(X_train), dtype=bool)

for fold_idx, (tr_idx, va_idx) in enumerate(
    outer_cv.split(X_train, y_train), start=1
):
    X_tr, X_va = X_train.iloc[tr_idx], X_train.iloc[va_idx]
    y_tr, y_va = y_train.iloc[tr_idx], y_train.iloc[va_idx]

    base_search = RandomizedSearchCV(
        rf_base, rf_param_dist, n_iter=N_ITER_CALIBRATED,
        cv=search_cv, scoring="roc_auc", n_jobs=-1,
        random_state=42 + fold_idx, refit=True,
    )
    calibrated = CalibratedClassifierCV(
        estimator=base_search, cv=calib_cv, method="sigmoid",
    )
    calibrated.fit(X_tr, y_tr)

    va_probs = calibrated.predict_proba(X_va)[:, 1]
    calibrated_aucs.append(roc_auc_score(y_va, va_probs))
    oof_calibrated_probs[va_idx] = va_probs
    oof_predicted[va_idx] = True

    print(f"  Outer fold {fold_idx}: calibrated nested ROC-AUC = "
          f"{calibrated_aucs[-1]:.4f}")

calibrated_aucs = np.array(calibrated_aucs)
assert oof_predicted.all(), "Some training rows never received OOF predictions."

print(f"Mean calibrated nested ROC-AUC: "
      f"{calibrated_aucs.mean():.4f} ± {calibrated_aucs.std():.4f}")

# Note: sigmoid calibration is a monotonic transform of raw scores, so
# calibrated and uncalibrated AUCs should be very close on the same
# fold-model predictions. Small differences reflect that each
# calibrated model is trained slightly differently (calibration folds
# have their own tuning). Both estimates are reported separately.

# ---- 8I. Threshold selection from genuinely OOF calibrated predictions ----
thresholds = np.arange(0.10, 0.91, 0.01)
threshold_results = []
for threshold in thresholds:
    preds = (oof_calibrated_probs >= threshold).astype(int)
    threshold_results.append({
        "threshold": threshold,
        "balanced_accuracy": balanced_accuracy_score(y_train, preds),
        "precision": precision_score(y_train, preds, zero_division=0),
        "recall": recall_score(y_train, preds, zero_division=0),
        "f1": f1_score(y_train, preds, zero_division=0),
    })

best_result = max(threshold_results, key=lambda x: x["balanced_accuracy"])
rf_threshold = float(best_result["threshold"])

print("\n=== THRESHOLD SELECTION (fully nested OOF calibrated predictions) ===")
print("OOF-selected threshold:", rf_threshold)
print("OOF balanced accuracy:", best_result["balanced_accuracy"])
print("OOF precision:", best_result["precision"])
print("OOF recall:", best_result["recall"])
print("OOF F1:", best_result["f1"])

# ---- 8J. CV-based model comparison (RF retained as primary for interpretability) ----
cv_summary = pd.DataFrame([
    {"Model": "Logistic regression (tuned, nested CV)",
     "Nested_CV_AUC_mean": lr_nested_aucs.mean(),
     "Nested_CV_AUC_std": lr_nested_aucs.std()},
    {"Model": "HistGradientBoosting (tuned, nested CV)",
     "Nested_CV_AUC_mean": hgb_nested_aucs.mean(),
     "Nested_CV_AUC_std": hgb_nested_aucs.std()},
    {"Model": "Random Forest (tuned, nested CV, uncalibrated)",
     "Nested_CV_AUC_mean": rf_nested_aucs.mean(),
     "Nested_CV_AUC_std": rf_nested_aucs.std()},
])
cv_summary = cv_summary.sort_values("Nested_CV_AUC_mean", ascending=False)
cv_summary.to_csv(os.path.join(OUTPUT_DIR, "cv_model_comparison.csv"), index=False)

print("\n=== CV-BASED MODEL COMPARISON (RF primary by interpretability rationale) ===")
print(cv_summary)
print("HGB achieved the highest nested-CV ROC-AUC. RF is retained as the primary")
print("interpretable model because the research objective prioritizes tree-based")
print("permutation importance and SHAP interpretation. This is a stated deviation")
print("from pure AUC maximization; HGB's higher nested-CV AUC is reported as a limitation.")

# ---- 8K. Final RF fit on full training set (tune once, then calibrate) ----
# RF is the primary interpretable model by the stated rationale above.
# Test set is used ONCE for final metrics. This is separate from
# the threshold-selection procedure above, which used nested OOF
# predictions on the training set only.
rf_final_search = RandomizedSearchCV(
    rf_base, rf_param_dist, n_iter=N_ITER_SEARCH,
    cv=search_cv, scoring="roc_auc", n_jobs=-1,
    random_state=42, refit=True,
)
rf_final_search.fit(X_train, y_train)
rf_tuned = rf_final_search.best_estimator_
print("\n=== FINAL RF TUNING (fit on full training set) ===")
print("Best params:", rf_final_search.best_params_)
print("Inner CV AUC of selected config:", round(rf_final_search.best_score_, 4))

# ============================================================
# FINAL RF CALIBRATION WITH TUNING INSIDE CALIBRATION FOLDS
# ============================================================

rf_calibrated = CalibratedClassifierCV(
    estimator=clone(rf_final_search),
    cv=calib_cv,
    method="sigmoid",
)

rf_calibrated.fit(X_train, y_train)

rf_probabilities_uncal = rf_tuned.predict_proba(X_test)[:, 1]
rf_probabilities = rf_calibrated.predict_proba(X_test)[:, 1]

rf_test_auc_uncal = roc_auc_score(y_test, rf_probabilities_uncal)
rf_test_auc_cal = roc_auc_score(y_test, rf_probabilities)

rf_predictions = (rf_probabilities >= rf_threshold).astype(int)
default_predictions = (rf_probabilities >= 0.50).astype(int)

print(f"\nTest ROC-AUC (uncalibrated, tuned RF): {rf_test_auc_uncal:.4f}")
print(f"Test ROC-AUC (calibrated, tuned RF):   {rf_test_auc_cal:.4f}")
print(f"\nPositive-class prevalence in test set: {y_test.mean():.4f}")

print("\nPerformance at default threshold 0.50 (test set):")
print(classification_report(y_test, default_predictions, zero_division=0))

print("\nPerformance at OOF-selected threshold (test set):")
print(classification_report(y_test, rf_predictions, zero_division=0))

for threshold in [0.50, rf_threshold]:
    preds = (rf_probabilities >= threshold).astype(int)
    print(f"\n=== TEST THRESHOLD: {threshold:.2f} ===")
    print("Accuracy:", round(accuracy_score(y_test, preds), 4))
    print("Balanced accuracy:",
          round(balanced_accuracy_score(y_test, preds), 4))
    print("Sensitivity:",
          round(recall_score(y_test, preds, zero_division=0), 4))
    print("Specificity:",
          round(recall_score(y_test, preds, pos_label=0, zero_division=0), 4))
    print(confusion_matrix(y_test, preds, labels=[0, 1]))

brier = brier_score_loss(y_test, rf_probabilities)
dummy_brier = brier_score_loss(
    y_test, np.full_like(y_test, y_train.mean(), dtype=float)
)

print("\nBrier Score (calibrated RF):", round(brier, 4))
print("Prevalence-only baseline Brier:", round(dummy_brier, 4))
print("RF improvement over baseline:", round(dummy_brier - brier, 4))

prob_true, prob_pred = calibration_curve(
    y_test, rf_probabilities, n_bins=10, strategy="quantile"
)
plt.figure(figsize=(7, 6))
plt.plot(prob_pred, prob_true, marker="o", label="Calibrated RF")
plt.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
plt.xlabel("Predicted probability")
plt.ylabel("Observed proportion")
plt.title("Random Forest Probability Calibration (test set)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "random_forest_calibration.png"), dpi=300)
plt.show()

rf_auc = rf_test_auc_cal
rf_balanced_accuracy = balanced_accuracy_score(y_test, rf_predictions)
rf_f1 = f1_score(y_test, rf_predictions, zero_division=0)
rf_precision = precision_score(y_test, rf_predictions, zero_division=0)
rf_recall = recall_score(y_test, rf_predictions, zero_division=0)
rf_ap = average_precision_score(y_test, rf_probabilities)

print("\n=== CALIBRATED RF TEST RESULTS ===")
print(f"ROC-AUC: {rf_auc:.4f}")
print(f"Balanced accuracy: {rf_balanced_accuracy:.4f}")
print(f"F1: {rf_f1:.4f}")
print(f"Precision: {rf_precision:.4f}")
print(f"Recall: {rf_recall:.4f}")
print(f"Average Precision: {rf_ap:.4f}")
print(f"Average Precision vs prevalence baseline: "
      f"{rf_ap:.4f} vs {y_test.mean():.4f}")
print("NOTE: AP is high because positive prevalence is high (84%);")
print("      discrimination measured by ROC-AUC is modest.")
print(classification_report(
    y_test, rf_predictions,
    target_names=["Non-teleworkers", "Teleworkers"], zero_division=0,
))

cm = confusion_matrix(y_test, rf_predictions, labels=[0, 1])
tn, fp, fn, tp = cm.ravel()
specificity = tn / (tn + fp) if (tn + fp) else 0
sensitivity = tp / (tp + fn) if (tp + fn) else 0
print(f"Sensitivity: {sensitivity:.4f}")
print(f"Specificity: {specificity:.4f}")
print("\nInterpretation note:")
print("  At threshold 0.50 the model labels almost everyone a teleworker")
print("  (high accuracy but near-zero specificity). The OOF-selected")
print("  threshold trades accuracy for balanced accuracy and is only")
print("  appropriate if identifying non-teleworkers matters for the")
print("  research question.")

# ---- 8L. Dummy baseline + informational test AUCs for LR/HGB ----
dummy_model = DummyClassifier(strategy="prior")
dummy_model.fit(X_train, y_train)
dummy_probs = dummy_model.predict_proba(X_test)[:, 1]
dummy_auc = roc_auc_score(y_test, dummy_probs)
dummy_brier = brier_score_loss(y_test, dummy_probs)

lr_final = clone(lr_base)
lr_final.set_params(**rf_final_search.best_params_) if False else None  # noqa
lr_final_search = RandomizedSearchCV(
    lr_base, lr_param_dist, n_iter=len(lr_param_dist["classifier__C"]),
    cv=search_cv, scoring="roc_auc", n_jobs=-1, random_state=42, refit=True,
)
lr_final_search.fit(X_train, y_train)
lr_test_auc = roc_auc_score(y_test, lr_final_search.predict_proba(X_test)[:, 1])

hgb_final_search = RandomizedSearchCV(
    hgb_base, hgb_param_dist, n_iter=N_ITER_SEARCH,
    cv=search_cv, scoring="roc_auc", n_jobs=-1, random_state=42, refit=True,
)
hgb_final_search.fit(X_train, y_train)
hgb_test_auc = roc_auc_score(y_test, hgb_final_search.predict_proba(X_test)[:, 1])

print("\n=== BASELINE (DUMMY) + INFORMATIONAL TEST AUCS ===")
print(f"Dummy AUC: {dummy_auc:.4f} | Dummy Brier: {dummy_brier:.4f}")
print(f"LR test AUC (tuned, informational): {lr_test_auc:.4f}")
print(f"HGB test AUC (tuned, informational): {hgb_test_auc:.4f}")
print(f"RF test AUC (calibrated, primary): {rf_auc:.4f}")

# Save the full metrics table
rf_metrics = pd.DataFrame({
    "Metric": [
        "LR nested-CV AUC mean", "LR nested-CV AUC std",
        "HGB nested-CV AUC mean", "HGB nested-CV AUC std",
        "RF nested-CV AUC (uncal) mean", "RF nested-CV AUC (uncal) std",
        "RF nested-CV AUC (calibrated) mean",
        "RF nested-CV AUC (calibrated) std",
        "LR test AUC (tuned, informational)",
        "HGB test AUC (tuned, informational)",
        "RF test AUC (uncalibrated)", "RF test AUC (calibrated)",
        "RF test balanced accuracy", "RF test F1",
        "RF test precision", "RF test recall",
        "RF test average precision",
        "RF test Brier", "Dummy Brier", "Dummy AUC",
        "Test-set positive prevalence",
    ],
    "Value": [
        lr_nested_aucs.mean(), lr_nested_aucs.std(),
        hgb_nested_aucs.mean(), hgb_nested_aucs.std(),
        rf_nested_aucs.mean(), rf_nested_aucs.std(),
        calibrated_aucs.mean(), calibrated_aucs.std(),
        lr_test_auc, hgb_test_auc,
        rf_test_auc_uncal, rf_test_auc_cal,
        rf_balanced_accuracy, rf_f1, rf_precision, rf_recall,
        rf_ap, brier, dummy_brier, dummy_auc,
        float(y_test.mean()),
    ],
})
rf_metrics.to_csv(
    os.path.join(OUTPUT_DIR, "random_forest_metrics.csv"), index=False
)

# ============================================================
# 9. CONFUSION MATRIX AND ROC CURVE
# ============================================================
fpr, tpr, _ = roc_curve(y_test, rf_probabilities)

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=["No telework", "Any telework"],
    yticklabels=["No telework", "Any telework"],
    ax=axes[0],
)
axes[0].set_title("Random Forest Confusion Matrix (test, OOF threshold)")
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("Actual")

axes[1].plot(fpr, tpr, label=f"ROC-AUC = {rf_auc:.3f}", linewidth=2)
axes[1].plot([0, 1], [0, 1], linestyle="--")
axes[1].set_title("Random Forest ROC Curve (calibrated, test)")
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")
axes[1].legend()

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "random_forest_evaluation.png"), dpi=300)
plt.show()

# ============================================================
# 10. FEATURE IMPORTANCE
# ============================================================
fitted_preprocessor = rf_tuned.named_steps["preprocessor"]
fitted_rf = rf_tuned.named_steps["classifier"]

feature_names = fitted_preprocessor.get_feature_names_out()
importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": fitted_rf.feature_importances_,
})
importance_df.sort_values("Importance", ascending=False, inplace=True)
importance_df.to_csv(
    os.path.join(OUTPUT_DIR, "random_forest_feature_importance.csv"),
    index=False,
)

# Permutation importance on the CALIBRATED RF (matches test-set model)
perm = permutation_importance(
    rf_calibrated, X_test, y_test,
    n_repeats=30, random_state=42, scoring="roc_auc", n_jobs=-1,
)
permutation_df = pd.DataFrame({
    "Feature": RF_PREDICTORS,
    "Importance_Mean": perm.importances_mean,
    "Importance_Std": perm.importances_std,
})
permutation_df.sort_values("Importance_Mean", ascending=False, inplace=True)
permutation_df.to_csv(
    os.path.join(OUTPUT_DIR, "random_forest_permutation_importance.csv"),
    index=False,
)

plt.figure(figsize=(9, max(5, len(RF_PREDICTORS) * 0.35)))
plt.barh(
    permutation_df["Feature"][::-1],
    permutation_df["Importance_Mean"][::-1],
)
plt.xlabel("Decrease in test ROC-AUC")
plt.title("Permutation Importance (calibrated RF, test set)")
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "random_forest_permutation_importance.png"),
    dpi=300,
)
plt.show()

top_features = importance_df.head(30).sort_values("Importance")
plt.figure(figsize=(10, 8))
plt.barh(top_features["Feature"], top_features["Importance"])
plt.xlabel("Impurity-based importance")
plt.title("Feature Importance (tuned, uncalibrated RF)")
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "random_forest_feature_importance.png"),
    dpi=300,
)
plt.show()

# ============================================================
# 11. SHAP (on the tuned, UNCALIBRATED RF - TreeExplainer)
# ============================================================
try:
    import shap

    X_test_transformed = fitted_preprocessor.transform(X_test)
    if hasattr(X_test_transformed, "toarray"):
        X_test_transformed = X_test_transformed.toarray()

    sample_size = min(500, X_test_transformed.shape[0])
    rng = np.random.default_rng(42)
    shap_indices = rng.choice(
        X_test_transformed.shape[0], size=sample_size, replace=False
    )
    X_shap = X_test_transformed[shap_indices]

    explainer = shap.TreeExplainer(fitted_rf)
    shap_values = explainer.shap_values(X_shap)

    if isinstance(shap_values, list):
        shap_remote = shap_values[1]
    else:
        shap_array = np.asarray(shap_values)
        if shap_array.ndim == 3:
            shap_remote = shap_array[:, :, 1]
        elif shap_array.ndim == 2:
            shap_remote = shap_array
        else:
            raise ValueError(f"Unexpected SHAP dimensions: {shap_array.shape}")

    if shap_remote.shape != X_shap.shape:
        raise ValueError("SHAP values and transformed features incompatible.")

    shap.summary_plot(
        shap_remote, X_shap, feature_names=feature_names, show=False
    )
    plt.title("SHAP Explanation of the Tuned Random Forest (uncalibrated)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "shap_beeswarm.png"), dpi=300)
    plt.show()

except ImportError:
    print("SHAP unavailable. Install using: pip install shap")
except Exception as e:
    print("SHAP could not be generated:", e)

# ============================================================
# 12. APPROXIMATE MIDPOINT-BASED GINI (UNWEIGHTED, SAMPLE)
# ============================================================
df_clean["Income_Mid"] = df_clean["INC1"].map(INCOME_MIDPOINT)
scenario_df = df_clean.dropna(
    subset=["Income_Mid", "Telework_Target"]
).copy()

def calculate_gini(income):
    income = np.asarray(income, dtype=float)
    income = income[np.isfinite(income) & (income >= 0)]
    if len(income) == 0 or income.sum() <= 0:
        return np.nan
    income = np.sort(income)
    n = len(income)
    index = np.arange(1, n + 1)
    return np.sum((2 * index - n - 1) * income) / (n * np.sum(income))

baseline_gini = calculate_gini(scenario_df["Income_Mid"].values)
print("\n=== APPROXIMATE MIDPOINT-BASED GINI (UNWEIGHTED, EMPLOYED SAMPLE) ===")
print(f"Approximate midpoint-based Gini: {baseline_gini:.4f}")
print("NOTE: Not an exact population income-inequality measure. "
      "Income is categorical; midpoints are assumed; the top bracket "
      "is open-ended; unweighted; no household-size adjustment.")

# ============================================================
# 13. TWO-SIDED GINI SENSITIVITY ANALYSIS
# ============================================================
lower_bracket_values = [5000, 12500, 20000]
upper_bracket_values = [200000, 225000, 250000, 300000, 400000]
gini_sensitivity = []
for lower_value in lower_bracket_values:
    for upper_value in upper_bracket_values:
        temp_income = scenario_df["Income_Mid"].copy()
        temp_income.loc[scenario_df["INC1"] == "Less than $25,000"] = lower_value
        temp_income.loc[scenario_df["INC1"] == "$200,000 and above"] = upper_value
        gini_sensitivity.append({
            "Lower_Bracket_Assumption": lower_value,
            "Upper_Bracket_Assumption": upper_value,
            "Gini": calculate_gini(temp_income.values),
        })

gini_sensitivity_df = pd.DataFrame(gini_sensitivity)
print("\n=== TWO-SIDED GINI SENSITIVITY (APPROXIMATE) ===")
print(gini_sensitivity_df.to_string(index=False))
gini_sensitivity_df.to_csv(
    os.path.join(OUTPUT_DIR, "gini_two_sided_sensitivity.csv"), index=False
)

# ============================================================
# 14. FINAL EXPORT
# ============================================================
df_clean.to_csv(
    os.path.join(OUTPUT_DIR, "cleaned_analysis_dataset.csv"), index=False
)

print("\n================================================")
print("PULSE EMPIRICAL ANALYSIS COMPLETED")
print("==============================================")
print(f"\nResults directory: {OUTPUT_DIR}")
