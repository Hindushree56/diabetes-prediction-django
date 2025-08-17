import os
import joblib
import numpy as np
from django.shortcuts import render

# Load the trained model
MODEL_PATH = os.path.join(os.path.dirname(__file__), "diabetes_model.pkl")
model = joblib.load(MODEL_PATH)   # RandomForest (or other classifier)

def home(request):
    prediction = None
    probability = None

    if request.method == "POST":
        try:
            # Collect form inputs
            data = [
                float(request.POST.get("Pregnancies")),
                float(request.POST.get("Glucose")),
                float(request.POST.get("BloodPressure")),
                float(request.POST.get("SkinThickness")),
                float(request.POST.get("Insulin")),
                float(request.POST.get("BMI")),
                float(request.POST.get("DiabetesPedigreeFunction")),
                float(request.POST.get("Age")),
            ]
            data = np.array(data).reshape(1, -1)

            # Get prediction and probability
            pred = model.predict(data)[0]
            proba = model.predict_proba(data)[0]  # [not_diabetic, diabetic]

            probability = round(max(proba) * 100, 2)
            prediction = "Diabetic" if pred == 1 else "Not Diabetic"

        except Exception as e:
            prediction = f"Error: {e}"

    return render(request, "home.html", {
        "prediction": prediction,
        "probability": probability
    })
