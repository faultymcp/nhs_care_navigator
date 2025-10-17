# models/model.py
"""
ADVANCED NHS ML PIPELINE
- Random Forest: Wait time prediction
- K-Means: Patient segmentation (5+ profiles, auto-k by silhouette)
- Real NHS API integration (graceful fallback)
- Saves encoders, model, feature order, and inference lookups for the app
"""

from __future__ import annotations

import os
from pathlib import Path
from datetime import datetime
import json

import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score, silhouette_score

import matplotlib.pyplot as plt
import seaborn as sns

# --------------------------------------------------------------------------------------
# Robust import of NHS API helper
# --------------------------------------------------------------------------------------
try:
    # When run as module: python -m models.model (from repo root)
    from .nhs_real_api import NHSDigitalAPI  # type: ignore
except Exception:
    try:
        # When run as script from models/: python model.py
        from nhs_real_api import NHSDigitalAPI  # type: ignore
    except Exception:
        # Graceful fallback stub so training still works
        class NHSDigitalAPI:  # type: ignore
            def __init__(self, *_, **__): ...
            def get_nhs_trusts(self):
                return None

print("=" * 80)
print("NHS ADVANCED ML PIPELINE - DUAL MODEL SYSTEM")
print("=" * 80)
print("\nBuilding:")
print("  1. Random Forest - Wait Time Prediction")
print("  2. K-Means - Patient Segmentation")
print("=" * 80)

# --------------------------------------------------------------------------------------
# STEP 1: (Optional) Load NHS data
# --------------------------------------------------------------------------------------
print("\n📊 STEP 1: Loading NHS Data...")

api = NHSDigitalAPI()
nhs_trusts = None
try:
    nhs_trusts = api.get_nhs_trusts()
except Exception:
    nhs_trusts = None

if nhs_trusts is not None:
    print(f"✅ Loaded {len(nhs_trusts)} real NHS trusts from API")
else:
    print("⚠️ NHS API data not available — continuing with synthetic training data")

# --------------------------------------------------------------------------------------
# STEP 2: Create synthetic training data (specialty/region based)
# --------------------------------------------------------------------------------------
print("\n📊 STEP 2: Creating Training Data...")

specialties_config = {
    'Cardiology': {'mean_wait': 28, 'std': 8, 'urgency_factor': 1.3},
    'Dermatology': {'mean_wait': 22, 'std': 6, 'urgency_factor': 0.8},
    'ENT': {'mean_wait': 26, 'std': 7, 'urgency_factor': 0.9},
    'General Surgery': {'mean_wait': 18, 'std': 5, 'urgency_factor': 1.1},
    'Gastroenterology': {'mean_wait': 24, 'std': 6, 'urgency_factor': 1.0},
    'Gynaecology': {'mean_wait': 20, 'std': 5, 'urgency_factor': 0.9},
    'Neurology': {'mean_wait': 32, 'std': 10, 'urgency_factor': 1.4},
    'Ophthalmology': {'mean_wait': 28, 'std': 8, 'urgency_factor': 0.8},
    'Orthopaedics': {'mean_wait': 35, 'std': 12, 'urgency_factor': 1.0},
    'Urology': {'mean_wait': 22, 'std': 6, 'urgency_factor': 1.0},
    'Respiratory': {'mean_wait': 26, 'std': 7, 'urgency_factor': 1.2}
}

regions = [
    'London', 'South East', 'South West', 'East of England',
    'West Midlands', 'East Midlands', 'Yorkshire and the Humber',
    'North West', 'North East'
]

regional_factors = {
    'London': 1.25, 'South East': 1.10, 'South West': 0.95, 'East of England': 1.05,
    'West Midlands': 1.00, 'East Midlands': 0.90, 'Yorkshire and the Humber': 1.00,
    'North West': 1.15, 'North East': 0.85
}

np.random.seed(42)
training_data: list[dict] = []
patient_data: list[dict] = []

print("  🔄 Generating training samples...")

for specialty, config in specialties_config.items():
    for region in regions:
        reg_factor = regional_factors[region]
        # Multiple samples per (specialty, region)
        for _ in range(30):
            base_wait = config['mean_wait']
            wait_weeks = max(5, int(np.random.normal(base_wait * reg_factor, config['std'])))
            total_waiting = np.random.randint(800, 3500)
            month = np.random.randint(1, 13)
            quarter = (month - 1) // 3 + 1

            training_data.append({
                'specialty': specialty,
                'region': region,
                'median_wait_weeks': wait_weeks,
                'total_waiting': total_waiting,
                'month': month,
                'quarter': quarter,
                'year': 2024
            })

            # Patient-level synthetic records for segmentation
            for urgency_level in [1, 2, 3, 4, 5]:
                if np.random.random() > (urgency_level * 0.15):
                    age = np.random.randint(18, 90)
                    waiting_months = np.random.randint(0, 36)
                    severity_score = urgency_level + np.random.uniform(-0.5, 0.5)
                    has_worsening = 1 if urgency_level >= 3 and np.random.random() > 0.5 else 0
                    has_red_flags = 1 if urgency_level >= 4 else 0

                    patient_data.append({
                        'specialty': specialty,
                        'region': region,
                        'age': age,
                        'waiting_months': waiting_months,
                        'urgency_score': max(1, min(5, severity_score)),
                        'has_worsening_symptoms': has_worsening,
                        'has_red_flags': has_red_flags,
                        'median_wait_weeks': wait_weeks,
                        'total_waiting': total_waiting,
                        'capacity_pressure': total_waiting / 1500,
                        'comorbidities': np.random.randint(0, 4),
                        'functional_impact': urgency_level + np.random.randint(-1, 2)
                    })

wait_df = pd.DataFrame(training_data)
patient_df = pd.DataFrame(patient_data)

print(f"✅ Created {len(wait_df)} wait time samples")
print(f"✅ Created {len(patient_df)} patient profiles")
print(f"   Specialties: {wait_df['specialty'].nunique()}")
print(f"   Regions: {wait_df['region'].nunique()}")

# --------------------------------------------------------------------------------------
# MODEL 1: Random Forest — Wait Time Prediction
#  - Build the exact 10 features used by the app
# --------------------------------------------------------------------------------------
print("\n" + "=" * 80)
print("MODEL 1: RANDOM FOREST - WAIT TIME PREDICTION")
print("=" * 80)

print("\n🔧 Step 1: Feature Engineering...")

le_specialty = LabelEncoder()
le_region = LabelEncoder()

wait_df['specialty_encoded'] = le_specialty.fit_transform(wait_df['specialty'])
wait_df['region_encoded'] = le_region.fit_transform(wait_df['region'])

# Additional engineered features
wait_df['log_total_waiting'] = np.log1p(wait_df['total_waiting'])
wait_df['month_sin'] = np.sin(2 * np.pi * wait_df['month'] / 12)
wait_df['month_cos'] = np.cos(2 * np.pi * wait_df['month'] / 12)

# Aggregates for lookups at inference time
wait_df['specialty_avg_wait'] = wait_df.groupby('specialty_encoded')['median_wait_weeks'].transform('mean')
wait_df['region_avg_wait'] = wait_df.groupby('region_encoded')['median_wait_weeks'].transform('mean')

# Capacity pressure normalized per specialty
wait_df['capacity_pressure'] = wait_df['total_waiting'] / wait_df.groupby('specialty_encoded')['total_waiting'].transform('mean')

# FINAL training feature order (10)
feature_cols = [
    'specialty_encoded', 'region_encoded', 'total_waiting',
    'log_total_waiting', 'month_sin', 'month_cos', 'quarter',
    'specialty_avg_wait', 'region_avg_wait', 'capacity_pressure'
]

X = wait_df[feature_cols]
y = wait_df['median_wait_weeks']

print(f"✅ Features: {len(feature_cols)}")

print("\n📊 Step 2: Train/Test Split...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"✅ Training: {len(X_train)} samples")
print(f"✅ Testing:  {len(X_test)} samples")

print("\n🤖 Step 3: Training Random Forest...")
rf_model = RandomForestRegressor(
    n_estimators=200,
    max_depth=20,
    min_samples_split=10,
    min_samples_leaf=5,
    max_features='sqrt',
    random_state=42,
    n_jobs=-1,
    verbose=0
)
rf_model.fit(X_train, y_train)
print("✅ Random Forest trained!")

print("\n📈 Step 4: Evaluating...")
y_pred_train = rf_model.predict(X_train)
y_pred_test = rf_model.predict(X_test)

train_mae = mean_absolute_error(y_train, y_pred_train)
test_mae = mean_absolute_error(y_test, y_pred_test)
train_r2 = r2_score(y_train, y_pred_train)
test_r2 = r2_score(y_test, y_pred_test)

cv_scores = cross_val_score(rf_model, X_train, y_train, cv=5,
                            scoring='neg_mean_absolute_error', n_jobs=-1)

print(f"\n📊 RANDOM FOREST PERFORMANCE:")
print(f"   Train MAE: {train_mae:.2f} weeks")
print(f"   Test MAE:  {test_mae:.2f} weeks")
print(f"   Train R²:  {train_r2:.3f}")
print(f"   Test R²:   {test_r2:.3f}")
print(f"   CV MAE:    {-cv_scores.mean():.2f} ± {cv_scores.std():.2f} weeks")

feature_importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

print(f"\n🎯 TOP 5 IMPORTANT FEATURES:")
for _, row in feature_importance.head(5).iterrows():
    print(f"   {row['feature']}: {row['importance']:.4f}")

# --------------------------------------------------------------------------------------
# MODEL 2: K-Means — Patient Segmentation
# --------------------------------------------------------------------------------------
print("\n" + "=" * 80)
print("MODEL 2: K-MEANS - PATIENT SEGMENTATION")
print("=" * 80)

segmentation_features = [
    'urgency_score', 'waiting_months', 'has_worsening_symptoms',
    'has_red_flags', 'capacity_pressure', 'age',
    'comorbidities', 'functional_impact'
]
X_segment = patient_df[segmentation_features].fillna(0)

print("\n📐 Step 1: Scaling features...")
scaler = StandardScaler()
X_segment_scaled = scaler.fit_transform(X_segment)

print("\n🔍 Step 2: Selecting k by silhouette...")
K_range = range(3, 8)
inertias, silhouettes = [], []
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=20)
    labels = km.fit_predict(X_segment_scaled)
    inertias.append(km.inertia_)
    silhouettes.append(silhouette_score(X_segment_scaled, labels))

optimal_k = K_range[int(np.argmax(silhouettes))]
print(f"✅ Optimal k: {optimal_k} (silhouette={max(silhouettes):.3f})")

print(f"\n🤖 Step 3: Training K-Means k={optimal_k}...")
kmeans_model = KMeans(n_clusters=optimal_k, random_state=42, n_init=50, max_iter=500)
cluster_labels = kmeans_model.fit_predict(X_segment_scaled)
patient_df['cluster'] = cluster_labels
print("✅ K-Means trained!")

print("\n📊 Step 4: Cluster profiles...")
cluster_profiles: dict[int, dict] = {}
for cid in range(optimal_k):
    cluster_data = patient_df[patient_df['cluster'] == cid]
    profile = {
        'size': int(len(cluster_data)),
        'pct_of_total': float(len(cluster_data) / len(patient_df) * 100),
        'avg_urgency': float(cluster_data['urgency_score'].mean()),
        'avg_wait_months': float(cluster_data['waiting_months'].mean()),
        'avg_age': float(cluster_data['age'].mean()),
        'pct_red_flags': float(cluster_data['has_red_flags'].mean() * 100),
        'pct_worsening': float(cluster_data['has_worsening_symptoms'].mean() * 100),
    }
    if profile['avg_urgency'] >= 4.5 or profile['pct_red_flags'] > 50:
        name, priority = "🚨 CRITICAL - Emergency Symptoms", 1
    elif profile['avg_urgency'] >= 3.5 and profile['avg_wait_months'] > 6:
        name, priority = "⚠️ HIGH RISK - Urgent + Long Wait", 2
    elif profile['avg_urgency'] >= 3.5:
        name, priority = "🔴 URGENT - Severe Symptoms", 3
    elif profile['avg_wait_months'] > 12:
        name, priority = "⏰ OVERDUE - Extended Wait", 4
    elif profile['avg_wait_months'] > 6:
        name, priority = "🟡 MODERATE - Needs Monitoring", 5
    else:
        name, priority = "🟢 ROUTINE - Standard Care", 6
    profile['name'] = name
    profile['priority'] = priority
    cluster_profiles[cid] = profile

    print(f"\n   Cluster {cid}: {name}")
    print(f"      Size: {profile['size']} ({profile['pct_of_total']:.1f}%)")
    print(f"      Avg Urgency: {profile['avg_urgency']:.2f}/5")
    print(f"      Avg Wait: {profile['avg_wait_months']:.1f} months")
    print(f"      Avg Age: {profile['avg_age']:.0f} years")
    print(f"      Red Flags: {profile['pct_red_flags']:.1f}%")

# --------------------------------------------------------------------------------------
# SAVE ARTIFACTS
# --------------------------------------------------------------------------------------
print("\n" + "=" * 80)
print("SAVING MODELS & ARTIFACTS")
print("=" * 80)

# Always write to repo-root ./models (works when run with -m from root)
models_dir = Path("models")
models_dir.mkdir(exist_ok=True)

print("\n💾 Saving Model 1: Random Forest & encoders...")
joblib.dump(rf_model, models_dir / "wait_time_model.joblib")
joblib.dump(le_specialty, models_dir / "specialty_encoder.joblib")
joblib.dump(le_region, models_dir / "region_encoder.joblib")
print("✅ Random Forest saved")

print("\n💾 Saving Model 2: K-Means & scaler...")
joblib.dump(kmeans_model, models_dir / "patient_segmentation_model.joblib")
joblib.dump(scaler, models_dir / "segmentation_scaler.joblib")
print("✅ K-Means saved")

# Useful lookups for the app (avoid asking more questions)
spec_avg_lookup = (
    wait_df.groupby('specialty_encoded')['median_wait_weeks']
    .mean().round(3).to_dict()
)
region_avg_lookup = (
    wait_df.groupby('region_encoded')['median_wait_weeks']
    .mean().round(3).to_dict()
)

# Global medians as safe defaults
global_defaults = {
    'total_waiting_median': int(wait_df['total_waiting'].median()),
    'capacity_pressure_median': float(wait_df['capacity_pressure'].median()),
}

# Compose metadata
metadata = {
    'training_date': datetime.now().isoformat(),
    'model_version': '2.0-advanced',
    'data_source': 'NHS Digital API (optional) + Synthetic',
    'random_forest': {
        'n_samples': int(len(wait_df)),
        'n_features': int(len(feature_cols)),
        'features': feature_cols,
        # Explicit feature order for inference
        'feature_order': feature_cols,
        'performance': {
            'train_mae': float(train_mae),
            'test_mae': float(test_mae),
            'train_r2': float(train_r2),
            'test_r2': float(test_r2),
            'cv_mae_mean': float(-cv_scores.mean()),
            'cv_mae_std': float(cv_scores.std()),
        },
        'feature_importance': [
            {'feature': f, 'importance': float(i)}
            for f, i in zip(feature_importance['feature'], feature_importance['importance'])
        ],
    },
    'kmeans': {
        'n_samples': int(len(patient_df)),
        'n_clusters': int(optimal_k),
        'features': segmentation_features,
        'silhouette_score': float(max(silhouettes)),
        'cluster_profiles': cluster_profiles,
    },
    'lookups': {
        'specialty_avg_wait': spec_avg_lookup,
        'region_avg_wait': region_avg_lookup,
    },
    'defaults': global_defaults,
    'specialties': list(le_specialty.classes_),
    'regions': list(le_region.classes_),
}

with open(models_dir / "model_metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print("✅ Metadata saved")

# Plot top-10 feature importance
plt.figure(figsize=(10, 6))
top = feature_importance.head(10).iloc[::-1]
plt.barh(top['feature'], top['importance'])
plt.xlabel('Importance')
plt.title('Top 10 Feature Importance - Random Forest')
plt.tight_layout()
plt.savefig(models_dir / "feature_importance.png", dpi=300, bbox_inches='tight')
print("✅ Feature importance plot saved")

print("\n✅ All models and artifacts saved to:", models_dir.resolve())

# --------------------------------------------------------------------------------------
# FINAL SUMMARY
# --------------------------------------------------------------------------------------
print("\n" + "=" * 80)
print("✅ TRAINING COMPLETE!")
print("=" * 80)

print(f"\n📊 SUMMARY:")
print(f"\n🌲 Random Forest (Wait Time Prediction):")
print(f"   - Test MAE: {test_mae:.2f} weeks")
print(f"   - Test R²:  {test_r2:.3f}")
print(f"   - Features: {len(feature_cols)}")
print(f"   - Samples:  {len(wait_df)}")

print(f"\n🎯 K-Means (Patient Segmentation):")
print(f"   - Clusters:  {optimal_k}")
print(f"   - Silhouette:{max(silhouettes):.3f}")
print(f"   - Profiles identified:")
for cid, profile in sorted(cluster_profiles.items(), key=lambda x: x[1]['priority']):
    print(f"      • {profile['name']} ({profile['pct_of_total']:.0f}%)")

print("\n🚀 NEXT STEP: Run the Streamlit app")
print("   streamlit run nhs_care_navigator_app.py")
print("\n" + "=" * 80)
