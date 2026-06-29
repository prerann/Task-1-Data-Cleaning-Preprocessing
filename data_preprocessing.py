import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler

# Load dataset
df = pd.read_csv("dataset/Titanic-Dataset.csv")

# Display first 5 rows
print(df.head())

# Explore dataset
print(df.info())
print(df.describe())
print(df.isnull().sum())

# Handle missing values
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Drop Cabin column
df.drop("Cabin", axis=1, inplace=True)

# Encode categorical features
label_encoder = LabelEncoder()
df["Sex"] = label_encoder.fit_transform(df["Sex"])
df["Embarked"] = label_encoder.fit_transform(df["Embarked"])

# Scale numerical features
scaler = StandardScaler()
df[["Age", "Fare"]] = scaler.fit_transform(df[["Age", "Fare"]])

# Boxplot before removing outliers
plt.figure(figsize=(8, 5))
sns.boxplot(data=df[["Age", "Fare"]])
plt.savefig("images/boxplot_before.png")
plt.show()

# Remove outliers using IQR
Q1 = df["Fare"].quantile(0.25)
Q3 = df["Fare"].quantile(0.75)
IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

df = df[(df["Fare"] >= lower) & (df["Fare"] <= upper)]

# Boxplot after removing outliers
plt.figure(figsize=(8, 5))
sns.boxplot(data=df[["Age", "Fare"]])
plt.savefig("images/boxplot_after.png")
plt.show()

# Save cleaned dataset
df.to_csv("output/cleaned_titanic.csv", index=False)

print("Dataset cleaned and saved successfully!")