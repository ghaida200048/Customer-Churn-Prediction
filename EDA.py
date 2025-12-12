# EDA.py — Visual Exploratory Data Analysis
# ------------------------ Step 0 -------------------------------
# EN: Import libraries needed for plotting.
# AR: استيراد المكتبات اللازمة للرسوم البيانية.
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# تحسين جودة الرسوم
sns.set(style="whitegrid", palette="Set2")


# ------------------------ Step 1 -------------------------------
# EN: Load the cleaned dataset we created earlier.
# AR: تحميل البيانات النظيفة التي حفظناها سابقًا.
df = pd.read_csv("telco_clean.csv")

print("✅ Clean dataset loaded!")
print(df.head())


# ------------------------ Step 2 -------------------------------
# EN: Plot churn distribution (basic and most important plot).
# AR: رسم توزيع العملاء حسب Churn (أهم رسم).
plt.figure(figsize=(6,4))
sns.countplot(data=df, x="Churn")
plt.title("Churn Distribution")
plt.show()


# ------------------------ Step 3 -------------------------------
# EN: Plot Contract type vs Churn.
# AR: رسم نوع العقد مقابل نسبة المغادرة.
plt.figure(figsize=(6,4))
sns.countplot(data=df, x="Contract", hue="Churn")
plt.title("Contract Type vs Churn")
plt.xticks(rotation=30)
plt.show()


# ------------------------ Step 4 -------------------------------
# EN: Plot InternetService vs Churn.
# AR: رسم نوع خدمة الإنترنت مقابل Churn.
plt.figure(figsize=(6,4))
sns.countplot(data=df, x="InternetService", hue="Churn")
plt.title("Internet Service vs Churn")
plt.show()


# ------------------------ Step 5 -------------------------------
# EN: Distribution of Monthly Charges.
# AR: توزيع الرسوم الشهرية.
plt.figure(figsize=(6,4))
sns.histplot(df["MonthlyCharges"], kde=True)
plt.title("Monthly Charges Distribution")
plt.show()


# ------------------------ Step 6 -------------------------------
# EN: Relationship between MonthlyCharges and Churn.
# AR: العلاقة بين الرسوم الشهرية و Churn.
plt.figure(figsize=(6,4))
sns.boxplot(data=df, x="Churn", y="MonthlyCharges")
plt.title("Monthly Charges vs Churn")
plt.show()


# ------------------------ Step 7 -------------------------------
# EN: Relationship between tenure and Churn.
# AR: علاقة مدة الاشتراك مع Churn.
plt.figure(figsize=(6,4))
sns.boxplot(data=df, x="Churn", y="tenure")
plt.title("Tenure vs Churn")
plt.show()


# ------------------------ Step 8 -------------------------------
# EN: Correlation heatmap for numeric features.
# AR: خريطة الارتباط للأعمدة الرقمية.
plt.figure(figsize=(8,6))
sns.heatmap(df[["tenure", "MonthlyCharges", "TotalCharges"]].corr(),
            annot=True,
            cmap="Blues")
plt.title("Correlation Heatmap (Numeric Features)")
plt.show()

df.shape
df.info()
df.describe()
df.isnull().sum()
df['Churn'].value_counts()
df['Contract'].value_counts()
df['InternetService'].value_counts()


# ------------------------ END -------------------------------
print("\n✨ All EDA visualizations generated successfully!")
