# ------------------------ Step 0 -------------------------------
# EN: Import basic libraries needed for loading and cleaning data.
# AR: استيراد المكتبات الأساسية لتحميل وتنظيف البيانات.
import os
import pandas as pd

# ------------------------ Step 1 -------------------------------
# EN: Print all files in the current folder to ensure the CSV is present.
# AR: طباعة كل الملفات الموجودة في المجلد للتأكد أن ملف CSV موجود.
print("📄 Files inside current folder:")
for f in os.listdir():
    print("-", f)

# ------------------------ Step 2 -------------------------------
# EN: Load the raw Telco dataset from the CSV file.
# AR: تحميل بيانات العملاء الخام من ملف CSV.
CSV_NAME = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
df = pd.read_csv(CSV_NAME)
print("\n✅ Dataset loaded successfully!")
print("Shape...", df.shape)
print("Columns:", list(df.columns))

# ------------------------ Step 3 -------------------------------
# EN: Show basic dataset information: dtypes + non-null counts.
# AR: عرض معلومات أساسية عن البيانات: أنواع الأعمدة + عدد القيم غير المفقودة.
print("\n📊 Dataset info:")
print(df.info())

# ------------------------ Step 4 -------------------------------
# EN: Show numeric summary statistics (mean, min, max, std...).
# AR: عرض إحصائيات الأعمدة الرقمية مثل المتوسط وأقل/أعلى قيمة.
print("\n📈 Numeric Summary:")
print(df.describe())

# ------------------------ Step 5 -------------------------------
# EN: Convert TotalCharges from text to numeric (invalid → NaN).
# AR: تحويل TotalCharges من نص إلى رقم (القيم غير الصالحة تصبح NaN).
df["TotalCharges_num"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
print("\n🧩 Missing values in TotalCharges_num:", df["TotalCharges_num"].isna().sum())

# ------------------------ Step 6 -------------------------------
# EN: Drop rows where TotalCharges_num is NaN (usually tenure = 0).
# AR: حذف الصفوف التي فيها TotalCharges_num مفقود (غالبًا tenure = 0).
df_clean = df.dropna(subset=["TotalCharges_num"]).copy()

# ------------------------ Step 7 -------------------------------
# EN: Drop customerID (identifier, not useful for prediction).
# AR: حذف customerID لأنه معرّف لا يفيد في النموذج.
df_clean.drop(columns=["customerID"], inplace=True)

# ------------------------ Step 8 -------------------------------
# EN: Drop old text TotalCharges and use the numeric one instead.
# AR: حذف العمود النصي TotalCharges والإبقاء على النسخة الرقمية.
df_clean.drop(columns=["TotalCharges"], inplace=True)
df_clean.rename(columns={"TotalCharges_num": "TotalCharges"}, inplace=True)

# ------------------------ Step 9 -------------------------------
# EN: Confirm numeric columns have correct dtypes.
# AR: التأكد أن الأعمدة الرقمية أصبحت من النوع الصحيح.
print("\n📏 Numeric dtypes check:")
print(df_clean[["tenure", "MonthlyCharges", "TotalCharges"]].dtypes)

# ------------------------ Step 10 ------------------------------
# EN: Show the first 10 cleaned rows for a quick look.
# AR: عرض أول 10 صفوف بعد التنظيف لفهم البيانات.
print("\n🔹 First 10 rows (cleaned):")
print(df_clean.head(10))

# ------------------------ Step 11 ------------------------------
# EN: Print final column names.
# AR: طباعة أسماء الأعمدة النهائية بعد التنظيف.
print("\n📋 Final column names:")
print(list(df_clean.columns))

# ------------------------ Step 12 ------------------------------
# EN: Print final shape (rows, columns).
# AR: طباعة عدد الصفوف والأعمدة بعد التنظيف.
print("\n📏 Final dataset shape:", df_clean.shape)

# ------------------------ Step 13 ------------------------------
# EN: Print number of unique values in each column.
# AR: طباعة عدد القيم الفريدة في كل عمود.
print("\n🔸 Unique value counts:")
for col in df_clean.columns:
    print(f"{col}: {df_clean[col].nunique()} unique values")

# ------------------------ Step 14 ------------------------------
# EN: Print churn distribution (count + percentage).
# AR: طباعة توزيع العملاء حسب Churn (عدد + نسبة مئوية).
print("\n🎯 Churn distribution:")
print(df_clean["Churn"].value_counts())
print((df_clean["Churn"].value_counts(normalize=True) * 100).round(2))

# ------------------------ Step 15 ------------------------------
# EN: Save cleaned dataset for next steps (EDA, modeling).
# AR: حفظ نسخة البيانات المنظّفة للخطوات القادمة (الرسوم والنمذجة).
OUT_CSV = "telco_clean.csv"
df_clean.to_csv(OUT_CSV, index=False)
print(f"\n💾 Saved cleaned dataset → {OUT_CSV}")

print("\n✨ DONE: Loading + Cleaning + Basic Exploration completed!")
