import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

sns.set_style("whitegrid")
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# Diabetes dataset load
diabetes = pd.read_csv("diabetes.csv")

# Heart disease dataset load
heart  = pd.read_csv("heart.csv")

# First 5 rows print
print("diabetes Dataset:")
print(diabetes.head())

print("\nheart Disease Dataset:")
print(heart.head())
print("Missing values in Diabetes dataset:\n", diabetes.isnull().sum())

# Heart
print("Missing values in Heart dataset:\n", heart.isnull().sum())
def clean_dataset(df, target_col, invalid_zero_cols=[]):

    for col in df.columns:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].median())

    for col in invalid_zero_cols:
        df[col] = df[col].replace(0, df[col].median())

    return df

diabetes = clean_dataset(diabetes, "Outcome", invalid_zero_cols=["Glucose","BloodPressure","SkinThickness","Insulin","BMI"])
heart = clean_dataset(heart, "target")


invalid_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

for col in invalid_cols:
    diabetes[col] = diabetes[col].replace(0, diabetes[col].median())

def remove_outliers(df, cols):
    for col in cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        df[col] = np.clip(df[col], lower, upper)
    return df

diabetes = remove_outliers(diabetes, invalid_cols + ["Pregnancies", "Age"])
def preprocess(df, target_col):
    X = df.drop(target_col, axis=1)
    y = df[target_col]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, X.columns

X_train_d, X_test_d, y_train_d, y_test_d, scaler_d, cols_d = preprocess(diabetes, "Outcome")
X_train_h, X_test_h, y_train_h, y_test_h, scaler_h, cols_h = preprocess(heart, "target")

from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier

# -------------------------
# Diabetes Model - XGBoost
# -------------------------

diabetes_model = XGBClassifier(
    n_estimators=500,
    learning_rate=0.01,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    eval_metric='logloss'
)

diabetes_model.fit(X_train_d, y_train_d)

diabetes_pred = diabetes_model.predict(X_test_d)

print("Accuracy:", accuracy_score(y_test_d, diabetes_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test_d, diabetes_pred))

print("\nClassification Report:")
print(classification_report(y_test_d, diabetes_pred))

heart_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42
)

heart_model.fit(X_train_h, y_train_h)

# Prediction
heart_pred = heart_model.predict(X_test_h)

# Accuracy
heart_acc = accuracy_score(y_test_h, heart_pred)

print("\n===== Heart Disease Prediction using Random Forest =====")
print("Accuracy:", heart_acc)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test_h, heart_pred))

print("\nClassification Report:")
print(classification_report(y_test_h, heart_pred))

import pickle

# Save diabetes model
pickle.dump(diabetes_model, open("diabetes_model.pkl", "wb"))

# Save heart model
pickle.dump(heart_model, open("heart_model.pkl", "wb"))

# Save scalers
pickle.dump(scaler_d, open("diabetes_scaler.pkl", "wb"))
pickle.dump(scaler_h, open("heart_scaler.pkl", "wb"))

print("Models Saved Successfully")