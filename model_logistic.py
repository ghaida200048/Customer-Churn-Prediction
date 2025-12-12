# ===============================================================
# EN: This script trains and evaluates a Logistic Regression model
#     using the preprocessed train/test data.
#
# AR: هذا الملف يقوم بتدريب وتقييم نموذج الانحدار اللوجستي
#     باستخدام بيانات التدريب والاختبار التي جهزناها مسبقاً.
# ===============================================================

# ------------------------ Step 0 -------------------------------
# EN: Import required libraries.
# AR: استيراد المكتبات اللازمة.
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
import seaborn as sns
import matplotlib.pyplot as plt

# تحسين شكل الرسوم
sns.set(style="whitegrid", palette="Set2")


# ------------------------ Step 1 -------------------------------
# EN: Load preprocessed train and test data from CSV files.
# AR: تحميل بيانات التدريب والاختبار الجاهزة من ملفات CSV.
X_train = pd.read_csv("X_train.csv")
X_test = pd.read_csv("X_test.csv")
y_train = pd.read_csv("y_train.csv").squeeze()  # تحويلها إلى Series
y_test = pd.read_csv("y_test.csv").squeeze()

print("✅ Loaded preprocessed data.")
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)


# ------------------------ Step 2 -------------------------------
# EN: Create a Logistic Regression model.
#     We set class_weight='balanced' to handle class imbalance.
# AR: إنشاء نموذج الانحدار اللوجستي.
#     نستخدم class_weight='balanced' للتعامل مع عدم توازن الفئات.
log_reg = LogisticRegression(
    max_iter=1000,      # زيادة عدد التكرارات ليتقارب النموذج
    class_weight="balanced",  # موازنة تأثير الفئات 0 و 1
    n_jobs=-1           # استخدام كل الأنوية المتاحة لتسريع التدريب
)

print("\n🧠 Logistic Regression model created.")


# ------------------------ Step 3 -------------------------------
# EN: Train (fit) the model on the training data.
# AR: تدريب النموذج على بيانات التدريب.
log_reg.fit(X_train, y_train)
print("✅ Model training completed.")


# ------------------------ Step 4 -------------------------------
# EN: Make predictions on the test set.
# AR: عمل تنبؤات على مجموعة الاختبار.
y_pred = log_reg.predict(X_test)

print("\n🔮 Sample predictions (first 20):")
print(y_pred[:20])
print("🔍 True labels (first 20):")
print(y_test[:20].values)


# ------------------------ Step 5 -------------------------------
# EN: Calculate evaluation metrics: Accuracy, Classification Report.
# AR: حساب مقاييس التقييم: الدقة، تقرير التصنيف (Precision, Recall, F1).
accuracy = accuracy_score(y_test, y_pred)
print("\n📏 Accuracy on TEST set:", round(accuracy, 4))

print("\n📋 Classification Report:")
print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))


# ------------------------ Step 6 -------------------------------
# EN: Compute and display confusion matrix.
# AR: حساب وعرض مصفوفة الالتباس (Confusion Matrix).
cm = confusion_matrix(y_test, y_pred)
print("\n🧩 Confusion Matrix (raw numbers):")
print(cm)

# رسم مصفوفة الالتباس كـ heatmap لسهولة الفهم
plt.figure(figsize=(4, 4))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Predicted No", "Predicted Yes"],
    yticklabels=["Actual No", "Actual Yes"]
)
plt.title("Confusion Matrix — Logistic Regression")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.show()


# ------------------------ END -------------------------------
print("\n✨ Logistic Regression training & evaluation completed.")
