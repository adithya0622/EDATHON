import pandas as pd
import numpy as np
import re
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge

def clean_study_hours(x):
    if pd.isna(x): return np.nan
    x = str(x).lower().strip()
    word_map = {'zero':0, 'one':1, 'two':2, 'three':3, 'four':4, 'five':5, 
                'six':6, 'seven':7, 'eight':8, 'nine':9, 'ten':10, 'eleven':11, 'twelve':12, 'thirteen':13}
    for w, n in word_map.items():
        if w in x: return float(n)
    nums = re.findall(r"[-+]?\d*\.\d+|\d+", x)
    if nums: return float(nums[0])
    return np.nan

def clean_dept(x):
    if pd.isna(x): return "UNKNOWN"
    return str(x).upper().replace('.', '').strip()

def clean_year(x):
    if pd.isna(x): return np.nan
    x = str(x).lower().strip()
    if x in ['1', '1st', 'first', 'i']: return 1
    if x in ['2', '2nd', 'second', 'ii']: return 2
    if x in ['3', '3rd', 'third', 'iii']: return 3
    if x in ['4', '4th', 'fourth', 'iv']: return 4
    try:
        return int(float(x))
    except:
        return np.nan

def clean_backlog(x):
    if pd.isna(x): return np.nan
    x = str(x).lower().strip()
    if x in ['true', 'yes', 'y', '1', '1.0']: return 1
    if x in ['false', 'no', 'n', '0', '0.0']: return 0
    return np.nan

def process_file(input_file, output_file):
    print(f"Loading data from {input_file}...")
    df = pd.read_csv(input_file)
    
    # 1. Handling Duplicates
    # Sort by enrollment date so the latest record for a duplicated student_id is kept
    df['enrollment_date_temp'] = pd.to_datetime(df['enrollment_date'], format='mixed', errors='coerce')
    df = df.sort_values('enrollment_date_temp').drop_duplicates(subset=['student_id'], keep='last')
    print(f"Rows after dropping duplicates: {len(df)}")
    
    # 2. Standardization & Type Casting
    df['dept'] = df['dept'].apply(clean_dept)
    df['year_of_study'] = df['year_of_study'].apply(clean_year)
    df['has_backlog'] = df['has_backlog'].apply(clean_backlog)
    df['study_hours_week'] = df['study_hours_week'].apply(clean_study_hours)
    
    # Re-apply datetime conversion to the actual column
    df['enrollment_date'] = df['enrollment_date_temp']
    df = df.drop(columns=['enrollment_date_temp'])
    
    # 3. Outlier and Impossible Value Treatment
    if 'attendance_pct' in df.columns:
        df.loc[(df['attendance_pct'] < 0) | (df['attendance_pct'] > 100), 'attendance_pct'] = np.nan
    if 'midterm_score' in df.columns:
        df.loc[(df['midterm_score'] < 0) | (df['midterm_score'] > 100), 'midterm_score'] = np.nan
    if 'fee_delay_days' in df.columns:
        df.loc[(df['fee_delay_days'] < 0) | (df['fee_delay_days'] > 365), 'fee_delay_days'] = np.nan
        
    # 4. Advanced Feature Engineering before imputation
    df['enroll_month'] = df['enrollment_date'].dt.month
    df['enroll_dayofweek'] = df['enrollment_date'].dt.dayofweek
    anchor_date = pd.to_datetime('2026-01-01')
    df['days_since_anchor'] = (df['enrollment_date'] - anchor_date).dt.days
    
    df['submission_ratio'] = df['assignments_submitted'] / df['assignments_total'].replace(0, np.nan)
    df['total_activity'] = df['library_visits_month'] + df['campus_wifi_logins']
    df['study_load'] = df['study_hours_week'] / df['credits_enrolled'].replace(0, np.nan)
    
    # Prepare data for KNN Imputer
    # We should drop string/datetime columns for the imputer
    df_impute = df.drop(columns=['student_id', 'enrollment_date', 'dept'])
    
    # Incorporate department via one-hot encoding just for context during imputation
    df_dept_dummies = pd.get_dummies(df['dept'], prefix='dept')
    df_impute = pd.concat([df_impute, df_dept_dummies], axis=1)
    
    print("Imputing missing values with IterativeImputer...")
    # 5. Imputation
    imputer = IterativeImputer(estimator=BayesianRidge(), max_iter=20, random_state=42)
    imputed_data = imputer.fit_transform(df_impute)
    df_imputed = pd.DataFrame(imputed_data, columns=df_impute.columns, index=df_impute.index)
    
    # Re-assign imputed values back to original dataframe 
    for col in df.columns:
        if col in df_imputed.columns:
            df[col] = df_imputed[col]
            
    # Round categorical/integer values appropriately
    cols_to_round = ['assignments_submitted', 'midterm_score', 'year_of_study', 
                     'has_backlog', 'fee_delay_days', 'library_visits_month',
                     'enroll_month', 'enroll_dayofweek', 'days_since_anchor']
    for col in cols_to_round:
        if col in df.columns:
            df[col] = df[col].round()

    # Recalculate engineered features to ensure consistency using imputed base values
    df['submission_ratio'] = df['assignments_submitted'] / df['assignments_total'].replace(0, np.nan)
    df['total_activity'] = df['library_visits_month'] + df['campus_wifi_logins']
    df['study_load'] = df['study_hours_week'] / df['credits_enrolled'].replace(0, np.nan)
            
    # 6. Output
    print(f"Final dataset shape: {df.shape}")
    print("Missing values after cleaning:\n", df.isnull().sum()[df.isnull().sum() > 0])
    
    df.to_csv(output_file, index=False)
    print(f"Saved to '{output_file}'")
    return df

def main():
    process_file('train.csv', 'train_cleaned.csv')
    try:
        process_file('dataset1_test.csv', 'dataset1_test_cleaned.csv')
    except Exception as e:
        print(f"Could not process test file: {e}")

if __name__ == '__main__':
    main()
