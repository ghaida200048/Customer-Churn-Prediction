# ------------------------ Step 0 -------------------------------
# EN: Import libraries
# AR: استيراد المكتبات اللازمة
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

sns.set(style="whitegrid")

# ------------------------ Step 1 -------------------------------
# EN: Load final preprocessed data (after encoding + SMOTE + scaling)
# AR: تحميل البيانات النهائية بعد الترميز + SMOTE + التقييس
print("📥 Loading final preprocessed data (for stacking)...")

X_train = pd.read_csv("X_train_final.csv")
X_test = pd.read_csv("X_test_final.csv")
y_train = pd.read_csv("y_train_final.csv").values.ravel()
y_test = pd.read_csv("y_test_final.csv").values.ravel()

print("✅ Data loaded for stacking.")
print("X_train shape:", X_train.shape)
print("X_test shape :", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape :", y_test.shape)

# ------------------------ Step 2 -------------------------------
# EN: Define base models (level-1 models)
# AR: تعريف النماذج الأساسية (المستوى الأول)
print("\n🧠 Creating base models for stacking...")

# Logistic Regression (simple, interpretable)
base_log_reg = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    solver="lbfgs"
)

# Random Forest (strong tree-based ensemble)
base_rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

# XGBoost (using strong tuned-like params from previous step)
base_xgb = XGBClassifier(
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42,
    tree_method="hist",
    n_estimators=400,
    max_depth=3,
    learning_rate=0.01,
    min_child_weight=1,
    gamma=0,
    subsample=0.7,
    colsample_bytree=0.9,
    scale_pos_weight=1.2
)

# ------------------------ Step 3 -------------------------------
# EN: Define final meta-model (level-2 model)
# AR: تعريف نموذج المستوى الثاني (يتعلم من مخرجات النماذج الأولى)
meta_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    solver="lbfgs"
)

# ------------------------ Step 4 -------------------------------
# EN: Build StackingClassifier with base models + meta model
# AR: بناء StackingClassifier يدمج النماذج الثلاثة في نموذج واحد
stacking_clf = StackingClassifier(
    estimators=[
        ("log_reg", base_log_reg),
        ("rf", base_rf),
        ("xgb", base_xgb)
    ],
    final_estimator=meta_model,
    stack_method="auto",  # يستخدم predict_proba أو decision_function حسب النموذج
    n_jobs=-1
)

print("\n🧱 Stacking classifier created (LogReg + RF + XGB → Meta LogReg).")

# ------------------------ Step 5 -------------------------------
# EN: Train stacking ensemble on training data
# AR: تدريب نموذج الـ Stacking على بيانات التدريب
print("\n🚀 Training stacking ensemble model...")
stacking_clf.fit(X_train, y_train)
print("✅ Stacking model training completed.")

# ------------------------ Step 6 -------------------------------
# EN: Make predictions on test set
# AR: عمل التوقعات على بيانات الاختبار
y_pred = stacking_clf.predict(X_test)

# ------------------------ Step 7 -------------------------------
# EN: Evaluate ensemble performance
# AR: تقييم أداء نموذج الـ Stacking
accuracy = accuracy_score(y_test, y_pred)
print(f"\n📏 Accuracy on TEST set (Stacking Ensemble): {accuracy:.4f}")

print("\n📋 Classification Report (Stacking Ensemble):")
print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))

# ------------------------ Step 8 -------------------------------
# EN: Confusion Matrix + heatmap
# AR: مصفوفة الالتباس + رسم حراري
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
plt.title("Stacking Ensemble — Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

print("\n✨ Stacking Ensemble evaluation completed successfully!")
