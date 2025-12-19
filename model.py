import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, roc_curve


from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline


from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier

def load_and_preprocess_data(filepath):
    """
    Loads data and performs advanced feature engineering.
    """
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath)
    

    df['transaction_date'] = pd.to_datetime(df['transaction_date'])
    df['transaction_hour'] = df['transaction_date'].dt.hour
    df['transaction_day_of_week'] = df['transaction_date'].dt.dayofweek
    df = df.drop(columns=['transaction_date'])
    
# Prevent division by zero if quantity is 0 (unlikely but safe)
    df['price_per_item'] = df['total_amount'] / df['quantity'].replace(0, 1)
    df['shipping_ratio'] = df['shipping_cost'] / df['total_amount'].replace(0, 1)
    

    bool_cols = ['discount_applied', 'refund_requested', 'velocity_flag', 
                 'geolocation_mismatch', 'device_fingerprint_new', 'involves_counterfeit']
    for col in bool_cols:
        if col in df.columns:
            df[col] = df[col].astype(int)
            
    # Drop IDs
    drop_cols = ['transaction_id', 'customer_id']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    
    return df

def train():
    # Load Data
    df = load_and_preprocess_data('cleaned_final.csv')
    
    # Split Data
    X = df.drop(columns=['involves_counterfeit'])
    y = df['involves_counterfeit']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Define Pipeline

    categorical_cols = ['customer_location', 'payment_method', 'shipping_speed']
    numerical_cols = [col for col in X.columns if col not in categorical_cols]
    
    # Preprocessing Step
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
        ]
    )
    
    # Model Pipeline with SMOTE
    
    try:
        model = XGBClassifier(random_state=42, eval_metric='logloss')
        print("Using XGBoost Classifier.")
    except ImportError:
        model = RandomForestClassifier(random_state=42)
        print("XGBoost not found. Fallback to RandomForest.")

    pipeline = ImbPipeline(steps=[
        ('preprocessor', preprocessor),
        ('smote', SMOTE(random_state=42)),
        ('classifier', model)
    ])
    
    param_grid = {
        'classifier__n_estimators': [100, 200],
        'classifier__max_depth': [3, 5, 7],
        'classifier__learning_rate': [0.01, 0.1]
    }
    
    
    if isinstance(model, RandomForestClassifier):
        param_grid = {
            'classifier__n_estimators': [100, 200],
            'classifier__max_depth': [10, 20],
            'classifier__min_samples_split': [2, 5]
        }

    print("Starting Grid Search...")
    grid_search = GridSearchCV(pipeline, param_grid, cv=3, scoring='f1', n_jobs=-1, verbose=1)
    grid_search.fit(X_train, y_train)
    
    best_model = grid_search.best_estimator_
    print(f"Best Params: {grid_search.best_params_}")
    
    # Evaluation
    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)[:, 1]
    
    print("\n--- Results ---")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"Recall: {recall_score(y_test, y_pred):.4f}")
    print(f"F1 Score: {f1_score(y_test, y_pred):.4f}")
    print(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")
    
    # Save Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title('Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.savefig('confusion_matrix.png')
    print("Saved confusion_matrix.png")
    
    # Serialization
    joblib.dump(best_model, 'grey_market_model.pkl')
    print("Model saved to grey_market_model.pkl")

if __name__ == "__main__":
    train()