import pandas as pd

df=pd.read_csv("data/creditcard.csv");

print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
print(f"fraud counts: {df['Class'].sum()}")
print(f"fraud rate: {df['Class'].mean() * 100:.4f}%")
print(f"missing values: {df.isnull().sum().sum()}")
print(f"class counts: {df['Class'].value_counts()}")
print(f"time range: {df['Time'].min()} to {df['Time'].max()}")