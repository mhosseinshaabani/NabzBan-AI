
import joblib
from skl2onnx import to_onnx
from skl2onnx.common.data_types import FloatTensorType

# بارگذاری مدل اصلی
model = joblib.load("arrhythmia_model.pkl")

# تبدیل مدل به ONNX
onnx_model = to_onnx(
    model,
    initial_types=[
        ("input", FloatTensorType([None, 6]))
    ],
    options={id(model): {"zipmap": False}},
    target_opset=17
)

# ذخیره مدل تبدیل‌شده
with open("arrhythmia_model.onnx", "wb") as file:
    file.write(onnx_model.SerializeToString())

print("Model converted successfully!")
print("Saved as: arrhythmia_model.onnx")
