# model_logistic_improved.py

# ------------------------ Step 0 -------------------------------
# EN: Import required libraries.
# AR: استيراد المكتبات اللازمة.

import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from imblearn.over_sampling import SMOTE
import seaborn as sns
import matplotlib.pyplot as plt

sns.set(style="whitegrid", palette="Blues")


# ------------------------ Step 1 -------------------------------
# EN: Load preprocessed train/test data saved from preprocess.py.
# AR: تحميل بيانات التدريب والاختبار التي حفظناها في preprocess.py.

X_train = pd.read_csv("X_train.csv")
X_test  = pd.read_csv("X_test.csv")
y_train = pd.read_csv("y_train.csv")["Churn_flag"]
y_test  = pd.read_csv("y_test.csv")["Churn_flag"]

print("✅ Loaded preprocessed data.")
print("X_train shape:", X_train.shape)
print("X_test shape :", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape :", y_test.shape)


# ------------------------ Step 2 -------------------------------
# EN: Check class balance BEFORE SMOTE.
# AR: فحص توازن الفئات قبل تطبيق SMOTE.

print("\n📊 Class distribution BEFORE SMOTE (y_train):")
print(y_train.value_counts(normalize=True).round(3))


# ------------------------ Step 3 -------------------------------
# EN: Apply SMOTE only on the TRAIN set to balance classes.
# AR: تطبيق SMOTE فقط على بيانات التدريب لموازنة فئة Churn.

smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

print("\n🧬 AFTER SMOTE — new train shape:")
print("X_train_res shape:", X_train_res.shape)
print("y_train_res shape:", y_train_res.shape)

print("\n📊 Class distribution AFTER SMOTE (y_train_res):")
print(y_train_res.value_counts(normalize=True).round(3))


# ------------------------ Step 4 -------------------------------
# EN: Scale features (StandardScaler) — fit on train, transform both.
# AR: مقياس القيم (Scaling) باستخدام StandardScaler — نطبقه على التدريب ثم على الاختبار.

scaler = StandardScaler()

# fit فقط على بيانات التدريب (بعد SMOTE)
X_train_scaled = scaler.fit_transform(X_train_res)
X_test_scaled  = scaler.transform(X_test)

print("\n📏 Scaling done. Example first row (scaled):")
print(X_train_scaled[0][:5])  # عرض أول 5 قيم من أول صف بعد السكيلينغ


# ------------------------ Step 5 -------------------------------
# EN: Define improved Logistic Regression model.
#  - class_weight='balanced' to handle imbalance.
#  - max_iter increased to ensure convergence.
# AR: تعريف نموذج Logistic Regression محسّن.
#  - نستخدم class_weight='balanced' لموازنة الفئات.
#  - نزيد max_iter لضمان تقارب التدريب بدون تحذيرات.

log_reg_improved = LogisticRegression(
    class_weight="balanced",
    max_iter=3000,
    solver="lbfgs",
    n_jobs=-1
)

print("\n🧠 Improved Logistic Regression model created.")


# ------------------------ Step 6 -------------------------------
# EN: Train the model on SMOTE+Scaled training data.
# AR: تدريب النموذج على بيانات التدريب بعد SMOTE و Scaling.

log_reg_improved.fit(X_train_scaled, y_train_res)
print("✅ Model training completed (improved version).")


# ------------------------ Step 7 -------------------------------
# EN: Predict on TEST set and evaluate.
# AR: التنبؤ على بيانات الاختبار وتقييم الأداء.

y_pred = log_reg_improved.predict(X_test_scaled)

print("\n🔮 Sample predictions (first 20):")
print(y_pred[:20])
print("🔍 True labels (first 20):")
print(y_test.values[:20])

# Accuracy
acc = accuracy_score(y_test, y_pred)
print(f"\n📏 Accuracy on TEST set (improved): {acc:.4f}")

# Classification report
print("\n📋 Classification Report (Improved Logistic Regression):")
print(classification_report(
    y_test,
    y_pred,
    target_names=["No Churn", "Churn"]
))


# ------------------------ Step 8 -------------------------------
# EN: Confusion Matrix visualization.
# AR: رسم مصفوفة الالتباس (Confusion Matrix) لعرض الأخطاء.

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(4, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Predicted No", "Predicted Yes"],
    yticklabels=["Actual No", "Actual Yes"]
)
plt.title("Confusion Matrix — Improved Logistic Regression")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

print("\n🧩 Confusion Matrix (numbers):")
print(cm)

print("\n✨ Improved Logistic Regression (SMOTE + Scaling + class_weight) completed!")
