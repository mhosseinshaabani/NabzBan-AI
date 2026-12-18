
from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# بارگذاری مدل
model = joblib.load("arrhythmia_model.pkl")

# ویژگی‌های مورد استفاده مدل
features = [
    "qt_interval",
    "t_wave_inversion",
    "lf_hf_ratio",
    "p_wave_amplitude",
    "blood_pressure_dia",
    "st_elevation"
]

# نام فارسی ویژگی‌ها
labels = {
    "qt_interval": "فاصله QT",
    "t_wave_inversion": "وارونگی موج T",
    "lf_hf_ratio": "نسبت LF به HF",
    "p_wave_amplitude": "دامنه موج P",
    "blood_pressure_dia": "فشار دیاستولیک",
    "st_elevation": "میزان ST"
}

# اطلاعات نمونه
sample_values = (
    pd.read_excel("arrhythmia.xlsx")[features]
    .median()
    .to_dict()
)


@app.route("/", methods=["GET", "POST"])
def home():

    result = None
    probability = None
    arrhythmia_probability = None
    normal_probability = None
    values = {}

    if request.method == "POST":

        try:
            input_values = []

            for feature in features:
                value = float(request.form[feature])
                values[feature] = value
                input_values.append(value)

            input_data = pd.DataFrame(
                [input_values],
                columns=features
            )

            prediction = model.predict(input_data)[0]
            probabilities = model.predict_proba(input_data)[0]

            class_probabilities = dict(
                zip(model.classes_, probabilities)
            )

            arrhythmia_probability = round(
                class_probabilities[1] * 100, 1
            )

            normal_probability = round(
                class_probabilities[0] * 100, 1
            )

            probability = round(
                class_probabilities[prediction] * 100, 1
            )

            if prediction == 1:
                result = "مدل کلاس آریتمی را پیش‌بینی کرده است."
            else:
                result = "مدل کلاس بدون آریتمی را پیش‌بینی کرده است."

        except ValueError:
            result = "لطفاً تمام ورودی‌ها را به‌صورت عددی وارد کنید."

    return render_template(
        "index.html",
        features=features,
        labels=labels,
        result=result,
        probability=probability,
        arrhythmia_probability=arrhythmia_probability,
        normal_probability=normal_probability,
        values=values,
        sample_values=sample_values
    )


if __name__ == "__main__":
    app.run(debug=True)
