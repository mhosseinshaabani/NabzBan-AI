import joblib
import numpy as np
import pandas as pd
import onnxruntime as ort

model = joblib.load("arrhythmia_model.pkl")

session = ort.InferenceSession(
    "arrhythmia_model.onnx",
    providers=["CPUExecutionProvider"]
)

features = [
    "qt_interval",
    "t_wave_inversion",
    "lf_hf_ratio",
    "p_wave_amplitude",
    "blood_pressure_dia",
    "st_elevation"
]

data = pd.read_excel("arrhythmia.xlsx")

samples = data[features].head(100).to_numpy(dtype=np.float32)

original_predictions = model.predict(
    pd.DataFrame(samples, columns=features)
)

input_name = session.get_inputs()[0].name

onnx_outputs = session.run(
    None,
    {input_name: samples}
)

onnx_predictions = np.array(onnx_outputs[0]).ravel()

print("Total samples:", len(samples))
print(
    "Matching predictions:",
    np.sum(original_predictions == onnx_predictions)
)

print(
    "All predictions match:",
    np.array_equal(original_predictions, onnx_predictions)
)