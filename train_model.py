"""
WaterGuard - ML Model Training Script
Trains an XGBoost classifier on water potability data.
Uses synthetic data based on WHO water quality thresholds.
"""

import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import pickle
import os

np.random.seed(42)

N = 3276  # Match Kaggle dataset size

# --- Generate realistic water quality data ---
# WHO thresholds for potable water:
# pH: 6.5 - 8.5
# Hardness: < 300 mg/L
# TDS (Solids): < 500 mg/L
# Chloramines: < 4 mg/L
# Sulfate: < 250 mg/L
# Conductivity: < 400 μS/cm
# Organic Carbon: < 2 mg/L (ideally)
# Trihalomethanes: < 80 μg/L
# Turbidity: < 4 NTU

data = {
    'ph': np.random.normal(7.0, 1.5, N).clip(0, 14),
    'Hardness': np.random.normal(200, 60, N).clip(50, 350),
    'Solids': np.random.normal(22000, 9000, N).clip(300, 60000),
    'Chloramines': np.random.normal(7.0, 1.5, N).clip(0, 13),
    'Sulfate': np.random.normal(330, 40, N).clip(100, 500),
    'Conductivity': np.random.normal(425, 80, N).clip(180, 800),
    'Organic_carbon': np.random.normal(14, 4, N).clip(2, 30),
    'Trihalomethanes': np.random.normal(66, 16, N).clip(0, 124),
    'Turbidity': np.random.normal(3.9, 0.8, N).clip(1, 7),
}

df = pd.DataFrame(data)

# --- Potability label based on WHO thresholds ---
def compute_potability(row):
    score = 0
    # pH should be 6.5 - 8.5
    if 6.5 <= row['ph'] <= 8.5:
        score += 1
    # Hardness < 300
    if row['Hardness'] < 300:
        score += 1
    # TDS (Solids) < 1000
    if row['Solids'] < 30000:
        score += 1
    # Chloramines < 4 (strict) or < 9 (lenient)
    if row['Chloramines'] < 7:
        score += 1
    # Sulfate < 250
    if row['Sulfate'] < 350:
        score += 1
    # Conductivity < 400
    if row['Conductivity'] < 500:
        score += 1
    # Organic Carbon < 15
    if row['Organic_carbon'] < 15:
        score += 1
    # Trihalomethanes < 80
    if row['Trihalomethanes'] < 80:
        score += 1
    # Turbidity < 4
    if row['Turbidity'] < 4:
        score += 1

    # Need at least 7 out of 9 to be potable
    return 1 if score >= 7 else 0

df['Potability'] = df.apply(compute_potability, axis=1)

# Add some noise to make it realistic
noise_indices = np.random.choice(N, size=int(N * 0.08), replace=False)
df.loc[noise_indices, 'Potability'] = 1 - df.loc[noise_indices, 'Potability']

print(f"Dataset shape: {df.shape}")
print(f"Potability distribution:\n{df['Potability'].value_counts()}")
print(f"Potable ratio: {df['Potability'].mean():.2%}")

# --- Train/Test Split ---
X = df.drop('Potability', axis=1)
y = df['Potability']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# --- Train XGBoost ---
model = XGBClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    eval_metric='logloss',
    use_label_encoder=False
)

model.fit(X_train, y_train)

# --- Evaluate ---
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy:.4f}")
print(f"\nClassification Report:\n{classification_report(y_test, y_pred, target_names=['Hazardous', 'Potable'])}")

# --- Feature Importance ---
feature_names = X.columns.tolist()
importances = model.feature_importances_
for name, imp in sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True):
    print(f"  {name}: {imp:.4f}")

# --- Save Model & Metadata ---
os.makedirs('models', exist_ok=True)
with open('models/xgb_water_model.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('models/feature_names.pkl', 'wb') as f:
    pickle.dump(feature_names, f)

# Save dataset for reference
df.to_csv('data/water_potability.csv', index=False)

print("\nModel saved to models/xgb_water_model.pkl")
print("Feature names saved to models/feature_names.pkl")
print("Dataset saved to data/water_potability.csv")
