# ------------------------ Step 0 -------------------------------
# EN: Import required libraries.
# AR: استيراد المكتبات المطلوبة.

import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

# ------------------------ Step 1 -------------------------------
# EN: Check that telco_clean.csv exists in the project folder.
# AR: التأكد من وجود ملف البيانات النظيف telco_clean.csv في مجلد المشروع.

print("📄 Files inside current folder:")
for f in os.listdir():
    print("-", f)

CSV_NAME = "telco_clean.csv"

if not os.path.exists(CSV_NAME):
    raise FileNotFoundError(f"❌ {CSV_NAME} not found. Please run the cleaning script first.")

# ------------------------ Step 2 -------------------------------
# EN: Load the cleaned dataset.
# AR: تحميل البيانات النظيفة من ملف CSV.

df = pd.read_csv(CSV_NAME)

print("\n✅ Clean dataset loaded!")
print("Shape (rows, columns):", df.shape)
print("Columns:", list(df.columns))

# ------------------------ Step 3 -------------------------------
# EN: Create target variable Churn_flag (0 = No, 1 = Yes).
# AR: إنشاء العمود الهدف Churn_flag (0 = No, 1 = Yes).

df["Churn_flag"] = df["Churn"].map({"No": 0, "Yes": 1})

print("\n🎯 Unique values in Churn:", df["Churn"].unique())
print("🎯 Unique values in Churn_flag:", df["Churn_flag"].unique())

# ------------------------ Step 4 -------------------------------
# EN: Split data into features (X) and target (y).
# AR: فصل البيانات إلى ميزات X وهدف y.

X = df.drop(columns=["Churn", "Churn_flag"])
y = df["Churn_flag"]

print("\n📦 Features shape (X):", X.shape)
print("🎯 Target shape (y):", y.shape)

# ------------------------ Step 5 -------------------------------
# EN: One-Hot Encode categorical columns using pandas.get_dummies.
# AR: ترميز الأعمدة التصنيفية باستخدام get_dummies.

X_encoded = pd.get_dummies(X, drop_first=True)

print("\n🔤 After encoding:")
print("X_encoded shape:", X_encoded.shape)
print("Example columns:", list(X_encoded.columns)[:10])

# ------------------------ Step 6 -------------------------------
# EN: Train/Test split (stratified to keep same churn ratio).
# AR: تقسيم البيانات إلى تدريب/اختبار مع الحفاظ على نفس نسبة Churn.

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n✂️ Train/Test split done.")
print("X_train shape:", X_train.shape)
print("X_test shape :", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape :", y_test.shape)

print("\n🎯 Churn distribution in TRAIN:")
print((y_train.value_counts(normalize=True)).round(3))

print("\n🎯 Churn distribution in TEST:")
print((y_test.value_counts(normalize=True)).round(3))

# ------------------------ Step 7 -------------------------------
# EN: Apply SMOTE ONLY on the training set to balance classes.
# AR: تطبيق SMOTE فقط على بيانات التدريب لموازنة الفئات.

smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

print("\n🧬 AFTER SMOTE — new train shape:")
print("X_train_res shape:", X_train_res.shape)
print("y_train_res shape:", y_train_res.shape)

print("\n📊 Class distribution AFTER SMOTE (y_train_res):")
print((y_train_res.value_counts(normalize=True)).round(3))

# ------------------------ Step 8 -------------------------------
# EN: Scale features using StandardScaler (fit on train, transform both).
# AR: مقياس القيم باستخدام StandardScaler (نقوم بالتدريب على train ثم نطبق على train و test).

scaler = StandardScaler()

# fit على بيانات التدريب بعد SMOTE
X_train_final = scaler.fit_transform(X_train_res)
# transform على بيانات الاختبار بدون SMOTE
X_test_final = scaler.transform(X_test)

print("\n📏 Scaling done.")
print("Example first row (scaled):", X_train_final[0][:5])

# ------------------------ Step 9 -------------------------------
# EN: Save processed datasets to CSV for all models to reuse.
# AR: حفظ البيانات المعالجة في ملفات CSV لإعادة استخدامها في جميع النماذج.

# نحول المصفوفات إلى DataFrame مع نفس أسماء الأعمدة
X_train_final_df = pd.DataFrame(X_train_final, columns=X_train_res.columns)
X_test_final_df = pd.DataFrame(X_test_final, columns=X_test.columns)

y_train_final_df = pd.DataFrame({"Churn_flag": y_train_res})
y_test_final_df = pd.DataFrame({"Churn_flag": y_test})

X_train_final_df.to_csv("X_train_final.csv", index=False)
X_test_final_df.to_csv("X_test_final.csv", index=False)
y_train_final_df.to_csv("y_train_final.csv", index=False)
y_test_final_df.to_csv("y_test_final.csv", index=False)

print("\n💾 Saved processed files:")
print("- X_train_final.csv")
print("- X_test_final.csv")
print("- y_train_final.csv")
print("- y_test_final.csv")

print("\n✨ Full preprocessing pipeline completed successfully!")
