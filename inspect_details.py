import pandas as pd
df = pd.read_csv('train.csv')
print("Duplicates in student_id:", df.duplicated(subset=['student_id']).sum())
print("Unique values in string columns:")
for col in df.select_dtypes(include=['object']).columns:
    print(f"\n--- {col} ---")
    print(df[col].value_counts().head(10))
    print(f"Total unique: {df[col].nunique()}")
