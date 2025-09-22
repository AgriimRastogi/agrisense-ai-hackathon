# Requirements: pandas, scikit-learn, joblib, xgboost
import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
import xgboost as xgb
import joblib

print("🚀 Starting Upgraded AI Model Training...")

# --- 1. Load Data ---
try:
    # Build a path to the CSV file relative to this script's location
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(script_dir, "seattle-weather.csv")
    
    df = pd.read_csv(csv_path)
    print(f"✅ Data loaded successfully from {csv_path}. Shape: {df.shape}")
except FileNotFoundError:
    print(f"❌ Error: Could not find seattle-weather.csv at the expected path: {csv_path}")
    exit()

# --- 2. Preprocess and Feature Engineering ---
df['date'] = pd.to_datetime(df['date'])
df['month'] = df['date'].dt.month
df['day'] = df['date'].dt.day

# Our AI will predict the weather based on these features
features = ['precipitation', 'temp_max', 'temp_min', 'wind', 'month', 'day']
X = df[features].fillna(df[features].median())
y = df['weather']
print("✅ Features and target prepared.")

# Encode the text labels ('sun', 'rain', etc.) into numbers for the AI
le = LabelEncoder()
y_enc = le.fit_transform(y)

# --- 3. Handle Imbalanced Data (The Secret Ingredient) ---
# Calculate weights to make the model care more about rare weather like 'snow'
class_weights = compute_class_weight(class_weight='balanced', classes=np.unique(y_enc), y=y_enc)
# XGBoost needs a dictionary of weights
weights_dict = {i: weight for i, weight in enumerate(class_weights)}
print("✅ Calculated class weights to handle data imbalance.")

# --- 4. Split Data for Training and Testing ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
)
print(f"✅ Data split: {X_train.shape[0]} training samples, {X_test.shape[0]} testing samples.")

# --- 5. Build and Train the Upgraded AI Pipeline ---
# We're using XGBoost, a powerful and accurate algorithm
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', xgb.XGBClassifier(
        objective='multi:softmax',
        num_class=len(le.classes_),
        eval_metric='mlogloss',
        use_label_encoder=False,
        scale_pos_weight=weights_dict, # Applying our weights here!
        n_estimators=150, # Tuned for better performance
        random_state=42
    ))
])

print("⏳ Training the new XGBoost model... (This might take a moment)")
pipeline.fit(X_train, y_train)
print("✅ Model training complete!")

# --- 6. Evaluate the New Model ---
y_pred = pipeline.predict(X_test)
print("\n--- Model Evaluation ---")
print(f"🎯 Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\n📊 Classification Report:\n", classification_report(y_test, y_pred, target_names=le.classes_, zero_division=0))

# --- 7. Save the Upgraded Model ---
# Build a path to save the model in the same directory as this script
script_dir = os.path.dirname(os.path.abspath(__file__))
model_save_path = os.path.join(script_dir, "weather_model.joblib")

joblib.dump({'pipeline': pipeline, 'label_encoder': le}, model_save_path)
print(f"\n✅ Upgraded model saved to: {model_save_path}")

