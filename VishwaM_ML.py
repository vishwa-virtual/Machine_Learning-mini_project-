import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# 1. LOAD DATA
df = pd.read_csv("diabetes.csv")
print(df.head())

# 2. PREPROCESSING
cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
for col in cols:
    df[col] = df[col].replace(0, np.nan)
    df[col].fillna(df[col].mean(), inplace=True)

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# 3. MODEL BUILD & TRAIN
model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
model.fit(X_train, y_train)

# 4. EVALUATION
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_prob))

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_prob)
plt.figure(figsize=(6, 4))
plt.plot(fpr, tpr, label="Random Forest")
plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Diabetes Prediction")
plt.legend()
plt.show()

# Feature Importance
importances = model.feature_importances_
features = X.columns

plt.figure(figsize=(7, 4))
sns.barplot(x=importances, y=features)
plt.title("Feature Importance - Random Forest")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.show()

# 5. SAVE / LOAD MODEL
joblib.dump(model, "diabetes_rf_model.pkl")
joblib.dump(scaler, "scaler.pkl")
print("Model and scaler saved successfully.")

loaded_model = joblib.load("diabetes_rf_model.pkl")
loaded_scaler = joblib.load("scaler.pkl")

# 6. NEW DATA PREDICTION
new_data = pd.DataFrame({
    "Pregnancies": [2],
    "Glucose": [130],
    "BloodPressure": [70],
    "SkinThickness": [25],
    "Insulin": [100],
    "BMI": [28.5],
    "DiabetesPedigreeFunction": [0.5],
    "Age": [35]
})

new_scaled = loaded_scaler.transform(new_data)
prediction = loaded_model.predict(new_scaled)
probability = loaded_model.predict_proba(new_scaled)[0][1]

print("Predicted Class (1 = Diabetes, 0 = No Diabetes):", int(prediction[0]))
print("Predicted Probability of Diabetes:", round(probability, 3))
