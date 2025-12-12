# ------------------------ Step 0 -------------------------------
# EN: Import required libraries for modeling and evaluation.
# AR: استيراد المكتبات اللازمة لبناء النموذج وتقييمه.

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# تحسين شكل الرسوم
sns.set(style="whitegrid", palette="Set2")


# ------------------------ Step 1 -------------------------------
# EN: Load the fully preprocessed datasets (after encoding, SMOTE, scaling).
# AR: تحميل البيانات المعالجة بالكامل (بعد الترميز و SMOTE و Scaling).

X_train = pd.read_csv("X_train_final.csv")
X_test  = pd.read_csv("X_test_final.csv")
y_train = pd.read_csv("y_train_final.csv")["Churn_flag"]
y_test  = pd.read_csv("y_test_final.csv")["Churn_flag"]

print("✅ Loaded preprocessed data for Random Forest.")
print("X_train shape:", X_train.shape)
print("X_test shape :", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape :", y_test.shape)


# ------------------------ Step 2 -------------------------------
# EN: Create the Random Forest model with reasonable hyperparameters.
# AR: إنشاء نموذج Random Forest مع بعض الإعدادات المعقولة.

rf_model = RandomForestClassifier(
    n_estimators=200,      # عدد الأشجار في الغابة
    random_state=42,       # ثابت للتكرار reproducibility
    n_jobs=-1,             # استخدام كل أنوية المعالج لتسريع التدريب
    max_depth=None,        # السماح للأشجار بالنمو بالكامل (ممكن نغيره لاحقًا)
)

print("\n🧠 Random Forest model created.")


# ------------------------ Step 3 -------------------------------
# EN: Train the model on the training data.
# AR: تدريب النموذج على بيانات التدريب.

rf_model.fit(X_train, y_train)
print("✅ Random Forest training completed.")


# ------------------------ Step 4 -------------------------------
# EN: Make predictions on the test set.
# AR: عمل تنبؤات على بيانات الاختبار.

y_pred = rf_model.predict(X_test)

print("\n🔮 Sample predictions (first 20):")
print(y_pred[:20])
print("🔍 True labels (first 20):")
print(y_test.values[:20])


# ------------------------ Step 5 -------------------------------
# EN: Compute evaluation metrics: accuracy, classification report.
# AR: حساب مقاييس التقييم: الدقة والتقرير التصنيفي.

accuracy = accuracy_score(y_test, y_pred)
print(f"\n📏 Accuracy on TEST set (Random Forest): {accuracy:.4f}")

print("\n📋 Classification Report (Random Forest):")
print(classification_report(
    y_test,
    y_pred,
    target_names=["No Churn", "Churn"]
))


# ------------------------ Step 6 -------------------------------
# EN: Confusion Matrix visualization.
# AR: رسم مصفوفة الالتباس لفهم التنبؤات الصحيحة والخاطئة.

cm = confusion_matrix(y_test, y_pred)
cm_df = pd.DataFrame(cm, index=["Actual No", "Actual Yes"],
                        columns=["Pred No", "Pred Yes"])

print("\n🧩 Confusion Matrix (raw numbers):")
print(cm_df)

plt.figure(figsize=(5,4))
sns.heatmap(cm_df, annot=True, fmt="d", cmap="Blues")
plt.title("Random Forest — Confusion Matrix")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.show()


# ------------------------ Step 7 -------------------------------
# EN: Show top 10 most important features in Random Forest.
# AR: عرض أهم 10 ميزات (Features) يعتمد عليها النموذج في القرار.

importances = rf_model.feature_importances_
feature_names = X_train.columns

feat_importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
}).sort_values(by="importance", ascending=False)

print("\n🏆 Top 10 important features (Random Forest):")
print(feat_importance_df.head(10))

plt.figure(figsize=(8,5))
sns.barplot(
    data=feat_importance_df.head(10),
    x="importance",
    y="feature"
)
plt.title("Top 10 Feature Importances — Random Forest")
plt.tight_layout()
plt.show()


# ------------------------ END -------------------------------
print("\n✨ Random Forest modeling and evaluation completed successfully!")
