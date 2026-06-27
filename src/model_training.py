import pandas as pd
import numpy as np
import os
import json
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, f1_score

def train_and_evaluate_model(data_path, model_output_path, metrics_output_path, importance_output_path):
    """
    Loads processed survey data, performs encoding, splits into train/test sets,
    trains a RandomForestClassifier, serializes the model, evaluates performance,
    and extracts feature importances.
    """
    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)
    
    # 1. Prepare Target Variable
    y = df['satisfaction_category']
    
    # 2. Prepare Features
    # Drop columns that are IDs, raw text, or derived directly from target/leakage
    cols_to_drop = ['employee_id', 'overall_satisfaction', 'satisfaction_category', 'open_comment', 'cleaned_comment']
    X_raw = df.drop(columns=cols_to_drop, errors='ignore')
    
    # 3. Categorical Encoding (department, role)
    categorical_cols = ['department', 'role']
    # Select cols to encode that actually exist in the dataframe
    cols_to_encode = [col for col in categorical_cols if col in X_raw.columns]
    
    print(f"Encoding categorical columns: {cols_to_encode}")
    # One-hot encode categorical features, using dtype=float to prevent boolean types
    X_encoded = pd.get_dummies(X_raw, columns=cols_to_encode, drop_first=False, dtype=float)
    
    print(f"Feature set shape after encoding: {X_encoded.shape}")
    feature_names = X_encoded.columns.tolist()
    
    # 4. Train-Test Split (80/20, stratified)
    print("Splitting data into train and test sets (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y, test_size=0.2, stratify=y, random_state=42
    )
    
    # 5. Initialize and Train Model
    print("Training RandomForestClassifier...")
    # Use class_weight='balanced' to handle any class imbalance
    clf = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
    clf.fit(X_train, y_train)
    
    # 6. Predict and Evaluate
    print("Evaluating model performance on test set...")
    y_pred = clf.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    # Using weighted average F1 score to account for potential class distribution imbalances
    f1_w = f1_score(y_test, y_pred, average='weighted')
    
    print("\nClassification Report:")
    report = classification_report(y_test, y_pred)
    print(report)
    
    metrics = {
        "accuracy": float(acc),
        "f1_score": float(f1_w)
    }
    
    # Save evaluation metrics
    print(f"Saving evaluation metrics to {metrics_output_path}...")
    with open(metrics_output_path, 'w') as f:
        json.dump(metrics, f, indent=4)
        
    # 7. Extract Feature Importances
    print("Extracting feature importances...")
    importances = clf.feature_importances_
    
    # Map back to feature names
    feat_importance_dict = {name: float(imp) for name, imp in zip(feature_names, importances)}
    # Sort descending
    sorted_importances = dict(sorted(feat_importance_dict.items(), key=lambda item: item[1], reverse=True))
    
    # Save feature importances
    print(f"Saving feature importances to {importance_output_path}...")
    with open(importance_output_path, 'w') as f:
        json.dump(sorted_importances, f, indent=4)
        
    # 8. Serialize Trained Model
    print(f"Serializing trained model to {model_output_path}...")
    joblib.dump(clf, model_output_path)
    
    print("Model training, evaluation, and serialization completed successfully.")
    return clf

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "data", "processed", "clean_survey_data.csv")
    model_output_path = os.path.join(base_dir, "satisfaction_model.pkl")
    metrics_output_path = os.path.join(base_dir, "evaluation_metrics.json")
    importance_output_path = os.path.join(base_dir, "feature_importance.json")
    
    train_and_evaluate_model(data_path, model_output_path, metrics_output_path, importance_output_path)
