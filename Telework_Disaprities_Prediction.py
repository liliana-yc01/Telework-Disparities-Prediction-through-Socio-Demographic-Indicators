import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import classification_report, roc_curve, auc, confusion_matrix

np.random.seed(42)

# ==========================================
# 1. INGESTION & DATA ARCHITECTURE
# ==========================================
df = pd.read_csv('/content/sample_data/pulse_data.csv', encoding='latin1', header=1, engine='python', on_bad_lines='skip')

# Keep all necessary columns for ML and both simulations
cols_to_keep = ['D3', 'D4', 'D6', 'INC1', 'VAC1', 'SPN5_DAYSTW2', 'INT1']
df_subset = df[cols_to_keep].copy()

# Drop the text description row
df_clean = df_subset.iloc[1:].dropna().copy()
print(f"Rows dropped due to missing values: {len(df_subset) - len(df_clean)}")

# Binary Target: 1 for Remote/Hybrid, 0 for Strictly On-Site
df_clean['Telework_Target'] = df_clean['SPN5_DAYSTW2'].apply(
    lambda x: 0 if str(x).strip().lower() == 'no' else 1
)
y = df_clean['Telework_Target']

# Dummy encode categorical predictors
predictors = ['D3', 'D4', 'D6', 'INC1', 'VAC1']
X = pd.get_dummies(df_clean[predictors], drop_first=True, dtype=int)

print(f"Machine Learning Matrix Ready.\nRows: {X.shape[0]}, Features: {X.shape[1]}\n")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Add income midpoint column for simulations
income_midpoint = {
    'Less than $25,000': 12500,
    '$25,000 - $34,999': 30000,
    '$35,000 - $49,999': 42500,
    '$50,000 - $74,999': 62500,
    '$75,000 - $99,999': 87500,
    '$100,000 - $149,999': 125000,
    '$150,000 - $199,999': 175000,
    '$200,000 and above': 250000
}
df_clean['Income_Mid'] = df_clean['INC1'].map(income_midpoint).fillna(62500).astype(float)

# ==========================================
# 2. RANDOM FOREST & MODEL EXPLAINABILITY
# ==========================================
rf_model = RandomForestClassifier(n_estimators=100, class_weight='balanced', max_depth=10, random_state=42, n_jobs=-1)

print("=== 5-FOLD CROSS-VALIDATION ACCURACY ===")
cv_scores = cross_val_score(rf_model, X_train, y_train, cv=5, scoring='roc_auc')
print(f"Mean CV ROC-AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})\n")

rf_model.fit(X_train, y_train)

# SHAP Explainer with corrected mapping
mapping = {
    'INC1_Less than $25,000': 'INC1_Less than $25k',
    'INC1_$200,000 and above': 'INC1_$200k and above',
    'INC1_$150,000 - $199,999': 'INC1_$150k-$199k',
    'INC1_$100,000 - $149,999': 'INC1_$100k-$149k',
    'INC1_$75,000 - $99,999': 'INC1_$75k-$99k',
    'INC1_$50,000 - $74,999': 'INC1_$50k-$74k',
    'INC1_$35,000 - $49,999': 'INC1_$35k-$49k',
    'INC1_$25,000 - $34,999': 'INC1_$25k-$34k'
}

explainer = shap.TreeExplainer(rf_model)
shap_values = explainer(X_test)
shap_values_remote = shap_values[:, :, 1] if len(shap_values.shape) == 3 else shap_values
shap_values_remote.feature_names = [mapping.get(col, col) for col in X.columns]

plt.figure(figsize=(14, 7))
shap.plots.beeswarm(shap_values_remote, show=False)
plt.xticks(rotation=45, ha='right', fontsize=10)
plt.subplots_adjust(bottom=0.25)
plt.title('Non-Linear Feature Interaction Impact: Remote Work (SHAP)', fontsize=14, pad=20)
plt.tight_layout()
plt.savefig('shap_beeswarm_final.pdf', bbox_inches='tight')
plt.show()

# ==========================================
# 3. UNBIASED LOGISTIC REGRESSION ODDS RATIOS
# ==========================================
lr_final = LogisticRegression(max_iter=1000, random_state=42, penalty=None)
lr_final.fit(X_train, y_train)

df_odds = pd.DataFrame({
    'Demographic Feature': X.columns,
    'Odds Ratio': np.exp(lr_final.coef_[0])
}).sort_values(by='Odds Ratio', ascending=False)

print("=== ACADEMIC ODDS RATIOS (UNSCALED BINARY INPUTS) ===")
print(df_odds.to_string(index=False))
print("\n")

# Model Evaluation Metrics Matrix
rf_preds = rf_model.predict(X_test)
cm = confusion_matrix(y_test, rf_preds)
fpr, tpr, _ = roc_curve(y_test, rf_model.predict_proba(X_test)[:, 1])
roc_auc = auc(fpr, tpr)

fig, ax = plt.subplots(1, 2, figsize=(16, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['On-Site', 'Remote'], yticklabels=['On-Site', 'Remote'], ax=ax[0])
ax[0].grid(False)
ax[0].set_title('Random Forest Confusion Matrix')
ax[0].set_xlabel('Predicted Work Status')
ax[0].set_ylabel('Actual Work Status')

ax[1].plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Curve (AUC = {roc_auc:.2f})')
ax[1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
ax[1].set_xlabel('False Positive Rate')
ax[1].set_ylabel('True Positive Rate')
ax[1].set_title('Receiver Operating Characteristic (ROC)')
ax[1].legend(loc="lower right")
plt.tight_layout()
plt.savefig('model_evaluation_metrics.png', dpi=300)
plt.show()

# ==========================================
# 4A. EMPIRICALLY-DRIVEN COUNTERFACTUAL SIMULATION
# ==========================================
def fast_gini(income_array):
    sorted_income = np.sort(income_array)
    n = len(income_array)
    index = np.arange(1, n + 1)
    return (np.sum((2 * index - n - 1) * sorted_income)) / (n * np.sum(sorted_income))

telework_rate_by_income = df_clean.groupby('INC1')['Telework_Target'].mean().sort_index()
mean_income_teleworkers = df_clean[df_clean['Telework_Target'] == 1]['Income_Mid'].mean()
mean_income_non_teleworkers = df_clean[df_clean['Telework_Target'] == 0]['Income_Mid'].mean()

target_income_bracket = '$200,000 and above'
target_telework_rate = telework_rate_by_income.get(target_income_bracket, 0.60)

def simulate_policy_counterfactual(df, model, subsidy_pct):
    X_sim = pd.get_dummies(df[predictors], drop_first=True, dtype=int)
    X_sim = X_sim.reindex(columns=X.columns, fill_value=0)
    telework_prob = model.predict_proba(X_sim)[:, 1]
    current_telework = model.predict(X_sim).astype(bool)

    low_income_mask = df['Income_Mid'] < 40000
    boosted_prob = telework_prob.copy()
    boosted_prob[low_income_mask] += subsidy_pct
    boosted_prob = np.clip(boosted_prob, 0, 1)

    new_telework = boosted_prob >= 0.5
    income = df['Income_Mid'].copy().values
    switchers = (~current_telework) & new_telework
    income[switchers] = mean_income_teleworkers

    return fast_gini(income)

def telework_rate_after_subsidy(df, model, subsidy_pct):
    X_sim = pd.get_dummies(df[predictors], drop_first=True, dtype=int)
    X_sim = X_sim.reindex(columns=X.columns, fill_value=0)
    telework_prob = model.predict_proba(X_sim)[:, 1]
    low_income_mask = df['Income_Mid'] < 40000

    boosted_prob = telework_prob.copy()
    boosted_prob[low_income_mask] += subsidy_pct
    boosted_prob = np.clip(boosted_prob, 0, 1)

    new_telework = boosted_prob >= 0.5
    return new_telework[low_income_mask].mean()

subsidy_sweep = np.linspace(0, 0.50, 100)
rates = [telework_rate_after_subsidy(df_clean, rf_model, s) for s in subsidy_sweep]
target_idx = np.argmin(np.abs(np.array(rates) - target_telework_rate))
required_subsidy = subsidy_sweep[target_idx]

subsidy_levels = np.linspace(0, 0.40, 9)
gini_results = [simulate_policy_counterfactual(df_clean, rf_model, s) for s in subsidy_levels]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
ax1.plot(subsidy_levels, gini_results, marker='o', color='darkblue')
ax1.axvline(required_subsidy, color='red', linestyle='--', label=f'Required subsidy: {required_subsidy:.0%}')
ax1.set_xlabel('Broadband Subsidy (% of low-income population)')
ax1.set_ylabel('Gini Coefficient')
ax1.set_title('Empirical Counterfactual: Gini vs. Subsidy')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(subsidy_sweep, rates, color='darkgreen')
ax2.axhline(target_telework_rate, color='orange', linestyle='--', label=f'Target rate: {target_telework_rate:.0%}')
ax2.axvline(required_subsidy, color='red', linestyle='--', label=f'Required subsidy: {required_subsidy:.0%}')
ax2.set_xlabel('Broadband Subsidy (% of low-income population)')
ax2.set_ylabel('Telework Rate (low-income group)')
ax2.set_title('Empirical Calibration: Telework Rate vs. Subsidy')
ax2.legend()
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# ==========================================
# 4B. CALIBRATED AGENT-BASED SIMULATION (10-YEAR)
# ==========================================
def simulate_city_policy_calibrated(broadband_investment_pct, df_source, years=10):
    np.random.seed(42)
    df_valid = df_source[['Income_Mid', 'INT1', 'Telework_Target']].dropna().copy()
    sampled_agents = df_valid.sample(n=2000, replace=True, random_state=42).copy()

    income = sampled_agents['Income_Mid'].values.astype(float)
    broadband_access = (sampled_agents['INT1'] == 'Yes').astype(float).values

    has_net = sampled_agents['INT1'] == 'Yes'
    remote_mask = sampled_agents['Telework_Target'] == 1

    try:
        avg_remote_net = sampled_agents[remote_mask & has_net]['Income_Mid'].mean()
        avg_onsite_no_net = sampled_agents[~remote_mask & ~has_net]['Income_Mid'].mean()
        empirical_multiplier = max(1.02, min(1.08, avg_remote_net / avg_onsite_no_net))
    except:
        empirical_multiplier = 1.042

    gini_history = [fast_gini(income)]

    for year in range(years):
        low_inc_mask = income < 40000
        disconnected_low_inc = low_inc_mask & (broadband_access < 1.0)

        num_to_connect = int(np.sum(disconnected_low_inc) * broadband_investment_pct)
        if num_to_connect > 0:
            connect_indices = np.where(disconnected_low_inc)[0]
            chosen_indices = np.random.choice(connect_indices, size=num_to_connect, replace=False)
            broadband_access[chosen_indices] = 1.0

        has_access_mask = broadband_access >= 1.0
        income[has_access_mask] *= (1.0 + (empirical_multiplier - 1.0) * 0.25)
        gini_history.append(fast_gini(income))

    return gini_history

plt.figure(figsize=(10, 5))
plt.plot(simulate_city_policy_calibrated(0.10, df_clean), label='10% Broadband Subsidy', marker='o', color='red')
plt.plot(simulate_city_policy_calibrated(0.30, df_clean), label='30% Broadband Subsidy', marker='s', color='navy')
plt.title('Empirically Calibrated 10-Year Gini Trajectory via Policy Interventions', fontsize=12, pad=15)
plt.xlabel('Year')
plt.ylabel('Calculated Gini Coefficient')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# ==========================================
# 5. K-MEANS PROFILING & DETERMINISTIC INTERVENTION
# ==========================================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
optimal_k = 3
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
df_clean['Cluster'] = kmeans.fit_predict(X_scaled)

cluster_summary = df_clean.groupby('Cluster')[predictors].agg(lambda x: x.mode()[0] if x.dtype == 'object' else 'mean')
print("=== CLUSTER DEMOGRAPHIC PROFILES ===")
print(cluster_summary)
print("\n")

def simulate_policy_impact_deterministic(df_input, shift_factor):
    """
    Deterministic policy impact: shift the first N low-income individuals.
    No random sampling to guarantee reproducible baseline lift.
    """
    df_sim = df_input.copy()
    low_inc_col = 'INC1_Less than $25,000'
    high_inc_col = 'INC1_$200,000 and above'

    if low_inc_col not in df_sim.columns or high_inc_col not in df_sim.columns:
        return None

    low_inc_mask = df_sim[low_inc_col] == 1
    total_low_income = low_inc_mask.sum()
    num_to_shift = int(shift_factor * total_low_income)

    if num_to_shift > 0:
        indices_to_shift = df_sim[low_inc_mask].index[:num_to_shift]
        df_sim.loc[indices_to_shift, low_inc_col] = 0
        df_sim.loc[indices_to_shift, high_inc_col] = 1

    return np.mean(rf_model.predict(df_sim))

improved_rate = simulate_policy_impact_deterministic(X_test, 0.10)
if improved_rate is not None:
    print(f"Deterministic Projected Rate after 10% Economic Uplift: {improved_rate:.2%}")
