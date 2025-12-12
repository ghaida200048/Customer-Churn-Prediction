# ------------------------ Step 0 -------------------------------
# EN: Import libraries
# AR: استيراد المكتبات اللازمة
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

sns.set(style="whitegrid")


# ------------------------ Step 1 -------------------------------
# EN: Load final preprocessed data (after SMOTE + scaling)
# AR: تحميل البيانات النهائية بعد المعالجة (SMOTE + Scaling)
print("📥 Loading final preprocessed data (with SMOTE + scaling)...")

X_train = pd.read_csv("X_train_final.csv")
X_test = pd.read_csv("X_test_final.csv")
y_train = pd.read_csv("y_train_final.csv").values.ravel()
y_test = pd.read_csv("y_test_final.csv").values.ravel()

print("✅ Data loaded.")
print("X_train shape:", X_train.shape)
print("X_test shape :", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape :", y_test.shape)


# ------------------------ Step 2 -------------------------------
# EN: Define base XGBoost model (no tuning yet)
# AR: تعريف نموذج XGBoost الأساسي قبل التّعديل
xgb_base = XGBClassifier(
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42,
    tree_method="hist"  # أسرع تدريبًا عادةً
)

print("\n🧠 Base XGBoost model created (before tuning).")


# ------------------------ Step 3 -------------------------------
# EN: Define strong hyperparameter search space
# AR: تعريف مجال بحث قوي لباراميترات XGBoost
param_dist = {
    # عدد الأشجار
    "n_estimators": [200, 400, 600, 800],

    # عمق الأشجار
    "max_depth": [3, 4, 5, 6, 8],

    # سرعة التّعلّم
    "learning_rate": [0.01, 0.03, 0.05, 0.1],

    # عدد العيّنات الدنيا في الورقة
    "min_child_weight": [1, 3, 5, 7],

    # Gamma: الحد الأدنى للكسب المطلوب لتقسيم جديد
    "gamma": [0, 0.1, 0.3, 0.5],

    # نسبة البيانات المستخدمة لكل شجرة
    "subsample": [0.7, 0.8, 0.9, 1.0],

    # نسبة الأعمدة المستخدمة لكل شجرة
    "colsample_bytree": [0.7, 0.8, 0.9, 1.0],

    # موازنة الكلاس الإيجابي (مع أن SMOTE عمل توازن، نجرّب حول 1)
    "scale_pos_weight": [0.8, 1.0, 1.2]
}

print("\n🎛 Strong hyperparameter search space defined.")


# ------------------------ Step 4 -------------------------------
# EN: Set up RandomizedSearchCV with many iterations (strong tuning)
# AR: تجهيز RandomizedSearchCV بعدد تكرارات كبير للحصول على أفضل ضبط
xgb_search = RandomizedSearchCV(
    estimator=xgb_base,
    param_distributions=param_dist,
    n_iter=80,              # تيوينغ قوي: 80 مجموعة باراميترات مختلفة
    scoring="f1",           # نركّز على F1 (مهم لفئة Churn)
    cv=3,                   # 3-fold cross validation
    verbose=1,
    random_state=42,
    n_jobs=-1               # استخدام كل الأنوية المتاحة للتسريع
)

print("\n🔍 Starting strong hyperparameter search (this can take some time)...")
xgb_search.fit(X_train, y_train)

print("\n✅ Hyperparameter search completed.")
print("🏆 Best parameters found:")
print(xgb_search.best_params_)
print("\nBest CV F1-score:", xgb_search.best_score_)


# ------------------------ Step 5 -------------------------------
# EN: Train final tuned model on all training data
# AR: تدريب النموذج المحسّن النهائي على بيانات التدريب كاملة
best_xgb = xgb_search.best_estimator_

print("\n🧠 Training final tuned XGBoost model on full training data...")
best_xgb.fit(X_train, y_train)
print("✅ Training of tuned XGBoost completed.")


# ------------------------ Step 6 -------------------------------
# EN: Evaluate tuned model on test set
# AR: تقييم النموذج المحسّن على بيانات الاختبار
y_pred = best_xgb.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"\n📏 Accuracy on TEST set (tuned XGBoost): {accuracy:.4f}")

print("\n📋 Classification Report (Tuned XGBoost):")
print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))


# ------------------------ Step 7 -------------------------------
# EN: Confusion matrix (numbers + heatmap)
# AR: مصفوفة الالتباس (أرقام + رسم حراري)
cm = confusion_matrix(y_test, y_pred)

print("\n🧩 Confusion Matrix (raw numbers):")
print(cm)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Pred No", "Pred Yes"],
    yticklabels=["Actual No", "Actual Yes"]
)
plt.title("Tuned XGBoost — Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

print("\n✨ Tuned XGBoost evaluation completed successfully!")
