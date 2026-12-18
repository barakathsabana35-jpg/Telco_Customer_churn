import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

data = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
print('Shape:', data.shape)
print(data.head())
print(data.info())

data['TotalCharges'] = pd.to_numeric(
    data['TotalCharges'], errors='coerce'
)
data = data.drop_duplicates()
data = data.dropna(
    subset=['tenure', 'MonthlyCharges', 'TotalCharges', 'Churn']
)
print("After Cleaning:", data.shape)
print(data.isnull().sum())

features = [
    'tenure',
    'MonthlyCharges',
    'TotalCharges',
    'Contract',
    'InternetService',
    'PaymentMethod',
    'OnlineSecurity',
    'TechSupport',
    'PaperlessBilling'
]
X = data[features].copy()
y = data['Churn'].map({'Yes': 1, 'No': 0})
print("Features Shape:", X.shape)
print("Target Shape:", y.shape)

X = pd.get_dummies(X, drop_first=True)
print("Encoded Features Shape:", X.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

scaler = StandardScaler()
numeric_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])
print("Feature Scaling Completed!")

model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train, y_train)
print("Model Training Completed!")

y_pred = model.predict(X_test)
print("Predictions Completed!")
print(y_pred[:10])

accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", accuracy)
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

results = pd.DataFrame({
    'Actual': y_test,
    'Predicted': y_pred
})
results.to_csv('churn_predictions.csv', index=False)
print("Predictions saved successfully!")