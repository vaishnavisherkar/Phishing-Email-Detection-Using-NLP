# data_loader.py - load dataset
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("dataset/raw/phishing_email.csv")
print("="*60)
print("DATASET LOADED SUCCESSFULLY")
print("="*60)

print("\nFirst Five Rows")
print(df.head())

print("\nLast Five Rows")
print(df.tail())

print("\nDataset Shape")
print(df.shape)

print("\nColumn Names")
print(df.columns)

print("\nDataset Information")
print(df.info())

print("\nStatistical Summary")
print(df.describe(include="all"))

print("\nMissing Values")
print(df.isnull().sum())

print("\nDuplicate Rows")
print(df.duplicated().sum())

print("\nData Types")
print(df.dtypes)

print(df["label"].value_counts())

df["label"].value_counts().plot(kind="bar")

plt.title("Phishing vs Legitimate Emails")
plt.xlabel("Class")
plt.ylabel("Count")

plt.show()

print("\nRandom Emails")
print(df.sample(5))

df.to_csv(
    "dataset/cleaned/loaded_dataset.csv",
    index=False
)