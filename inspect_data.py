import pandas as pd
import sys

def inspect_data(file_path):
    try:
        df = pd.read_csv(file_path)
        print("=== INFO ===")
        df.info()
        print("\n=== HEAD ===")
        print(df.head())
        print("\n=== MISSING VALUES ===")
        missing = df.isnull().sum()
        print(missing[missing > 0])
        print("\n=== DESCRIBE ===")
        print(df.describe(include='all'))
    except Exception as e:
        print(f"Error reading {file_path}: {e}")

if __name__ == "__main__":
    inspect_data('train.csv')
