
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# خواندن فایل اطلاعات
data = pd.read_excel("arrhythmia.xlsx")

# انتخاب 6 ویژگی مهم
features = [
    "qt_interval",
    "t_wave_inversion",
    "lf_hf_ratio",
    "p_wave_amplitude",
    "blood_pressure_dia",
    "st_elevation"
]

# جدا کردن اطلاعات و نتیجه
X = data[features]
y = data["arrhythmia"]

# تقسیم داده‌ها به آموزش و آزمون
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ساخت مدل
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)

# آموزش مدل
model.fit(X_train, y_train)

# پیش‌بینی
predictions = model.predict(X_test)

# ارزیابی مدل
accuracy = accuracy_score(y_test, predictions)

print("دقت مدل:")
print(accuracy * 100, "%")

print("\nگزارش عملکرد مدل:")
print(classification_report(y_test, predictions))

print("\nماتریس خطا:")
print(confusion_matrix(y_test, predictions))

# ذخیره مدل جدید
joblib.dump(model, "arrhythmia_model.pkl")

print("\nمدل جدید با موفقیت ذخیره شد.")
