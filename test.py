import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_squared_error, accuracy_score, f1_score, roc_auc_score
from imblearn.over_sampling import SMOTE
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder
import shap
from prophet import Prophet

# Load dataset
df = pd.read_csv("Ecommerce_data.csv", encoding='latin-1')

# Drop rows with missing target values
df = df.dropna(subset=['sales_per_order', 'profit_per_order'])

# --- Feature Engineering ---
# 1. Shipping Efficiency
df['shipping_efficiency'] = df['days_for_shipment_scheduled'] - df['days_for_shipment_real']

# Label encode categorical features including new one 'customer_segment'
label_cols = ['category_name', 'customer_region', 'shipping_type', 'customer_segment']
label_encoders = {}

for col in label_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

# New Features List
features = ['category_name', 'customer_region', 'shipping_type', 'customer_segment', 
            'order_quantity', 'days_for_shipment_scheduled', 'order_item_discount', 'shipping_efficiency']

# ---------------------
# Model 1: Sales Prediction (Regression)
# ---------------------
X1 = df[features]
y1 = df['sales_per_order']

X1_train, X1_test, y1_train, y1_test = train_test_split(X1, y1, test_size=0.2, random_state=42)

reg_model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
reg_model.fit(X1_train, y1_train)

# Save regression model
with open('models/sales_model222.pkl', 'wb') as f:
    pickle.dump(reg_model, f)

# ---------------------
# Model 2: Profit Classification (with XGBoost)
# ---------------------
df['profit_class'] = (df['profit_per_order'] > 0).astype(int)
X2 = df[features]
y2 = df['profit_class']

X2_train, X2_test, y2_train, y2_test = train_test_split(X2, y2, test_size=0.2, random_state=42)

# Apply SMOTE
smote = SMOTE(random_state=42)
X2_train_smote, y2_train_smote = smote.fit_resample(X2_train, y2_train)

clf_model = xgb.XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42)
clf_model.fit(X2_train_smote, y2_train_smote)

# Save classification model
with open('models/profit_model222.pkl', 'wb') as f:
    pickle.dump(clf_model, f)

# --- SHAP Explainer ---
explainer = shap.TreeExplainer(clf_model)
with open('models/shap_explainer.pkl', 'wb') as f:
    pickle.dump(explainer, f)

# ---------------------
# Model 3: Time-Series Forecasting (Prophet)
# ---------------------
try:
    ts_df = df[['order_date', 'sales_per_order']].copy()
    ts_df['order_date'] = pd.to_datetime(ts_df['order_date'], dayfirst=True)
    ts_data = ts_df.groupby('order_date')['sales_per_order'].sum().reset_index()
    ts_data.columns = ['ds', 'y']
    
    prophet_model = Prophet()
    prophet_model.fit(ts_data)
    
    with open('models/prophet_model.pkl', 'wb') as f:
        pickle.dump(prophet_model, f)
    print("✅ Prophet model trained and saved.")
except Exception as e:
    print(f"❌ Prophet Error: {e}")

# Save encoders
with open('models/label_encoders222.pkl', 'wb') as f:
    pickle.dump(label_encoders, f)

print("✅ Models, explainer, and encoders saved in 'models/' folder.")
