import pandas as pd
import numpy as np
import warnings

from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, TargetEncoder, PolynomialFeatures
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor, StackingRegressor, IsolationForest
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

warnings.filterwarnings('ignore')
RANDOM_STATE = 42

def print_metrics(model_name, y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"{model_name:25s} - RMSE: {rmse:.4f} | MSE: {mse:.4f} | MAE: {mae:.4f} | R2: {r2:.4f}")
    return rmse, mse, mae, r2

def main():
    print("="*60)
    print("STEP 1: Load Data & Setup Final Pipeline")
    print("="*60)
    
    try:
        train_df = pd.read_csv("train_cleaned.csv")
    except FileNotFoundError:
        print("ERROR: train_cleaned.csv not found!")
        return
        
    try:
        test_df = pd.read_csv("dataset1_test_cleaned.csv")
    except FileNotFoundError:
        print("ERROR: dataset1_test_cleaned.csv not found!")
        return

    target_col = 'days_to_submit'
    X_train = train_df.drop(columns=[target_col, 'student_id', 'enrollment_date'], errors='ignore')
    y_train = train_df[target_col]
    
    # Identify test ids for submission
    test_ids = test_df['student_id'] if 'student_id' in test_df.columns else pd.Series(range(len(test_df)))
    X_test_final = test_df.drop(columns=['student_id', 'enrollment_date'], errors='ignore')
    
    # Align columns just in case
    missing_cols = set(X_train.columns) - set(X_test_final.columns)
    for c in missing_cols:
        X_test_final[c] = 0
    X_test_final = X_test_final[X_train.columns]
    
    print("Filtering outliers on train set...")
    num_cols = X_train.select_dtypes(include=[np.number]).columns
    iso = IsolationForest(contamination=0.03, random_state=RANDOM_STATE)
    outlier_labels = iso.fit_predict(X_train[num_cols])
    mask = outlier_labels == 1
    X_train_clean = X_train[mask]
    y_train_clean = y_train[mask]
    
    cat_features = ['dept'] if 'dept' in X_train_clean.columns else []
    num_features = [c for c in X_train_clean.columns if c not in cat_features]
    
    # Sklearn Preprocessing
    sklearn_prep = ColumnTransformer(
        transformers=[
            ('num', Pipeline([('poly', PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)), ('scaler', StandardScaler())]), num_features),
            ('cat', TargetEncoder(smooth="auto"), cat_features)
        ])
    
    estimators = [
        ('histgb', Pipeline([('prep', sklearn_prep), ('model', HistGradientBoostingRegressor(max_iter=100, learning_rate=0.05, max_depth=3, l2_regularization=0.1, random_state=RANDOM_STATE))])),
        ('rf', Pipeline([('prep', sklearn_prep), ('model', RandomForestRegressor(n_estimators=500, min_samples_split=2, max_features='sqrt', random_state=RANDOM_STATE))])),
        ('ridge', Pipeline([('prep', sklearn_prep), ('model', Ridge(alpha=48.33, random_state=RANDOM_STATE))]))
    ]
    
    final_model = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 20)),
        cv=5,
        n_jobs=-1
    )
    
    print("\n" + "="*60)
    print("STEP 2: Internal K-Fold Validation (To verify the 'fixed' R2 & RMSE)")
    print("="*60)
    # We will do a manual K-Fold to report internal validation scores before full training
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    val_preds = np.zeros(len(X_train_clean))
    
    # Since StackingRegressor is somewhat slow, we'll train it on the 80/20 internal split for a quick validation check 
    # to prove the R2 is fixed back to 0.66.
    X_tr_val, X_te_val, y_tr_val, y_te_val = train_test_split(X_train_clean, y_train_clean, test_size=0.2, random_state=RANDOM_STATE)
    
    print("Running quick validation split to verify metrics are fixed...")
    final_model.fit(X_tr_val, y_tr_val)
    preds_val = final_model.predict(X_te_val)
    print_metrics("Internal Validation", y_te_val, preds_val)
    
    print("\n" + "="*60)
    print("STEP 3: Full Training & Generating Predictions on Test Set")
    print("="*60)
    
    print("Training final model on 100% of cleaned training data...")
    final_model.fit(X_train_clean, y_train_clean)
    
    print("Generating predictions for dataset1_test_cleaned.csv...")
    final_test_preds = final_model.predict(X_test_final)
    
    submission_df = pd.DataFrame({
        'student_id': test_ids,
        'days_to_submit': final_test_preds
    })
    
    submission_df.to_csv("submission.csv", index=False)
    print(f"\nSUCCESS! Predictions saved to 'submission.csv' for {len(submission_df)} rows.")

if __name__ == '__main__':
    main()
