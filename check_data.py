
import pandas as pd

# خواندن فایل اکسل
data = pd.read_excel("arrhythmia.xlsx")

# نمایش تعداد سطرها و ستون ها
print("تعداد سطرها و ستون ها:")
print(data.shape)

# نمایش نام ستون ها
print("\nنام ستون ها:")
print(data.columns)

# نمایش پنج سطر اول
print("\nپنج نمونه اول:")
print(data.head())

# بررسی اطلاعات خالی
print("\nتعداد اطلاعات خالی:")
print(data.isnull().sum())

# بررسی داده های تکراری
print("\nتعداد داده های تکراری:")
print(data.duplicated().sum())

# بررسی تعداد نمونه های هر گروه
print("\nتعداد نمونه های آریتمی:")
print(data["arrhythmia"].value_counts())

# نمایش نوع اطلاعات ستون ها
print("\nنوع داده های هر ستون:")
print(data.dtypes)