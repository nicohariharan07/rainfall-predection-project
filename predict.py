import os
import joblib
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "rainfall_model.pkl")

def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. Run train_model.py first."
        )
    return joblib.load(MODEL_PATH)

def predict_rainfall(min_temp, max_temp, humidity, wind_speed, pressure):
    model = load_model()
    features = np.array([[min_temp, max_temp, humidity, wind_speed, pressure]])
    prediction = model.predict(features)[0]
    return prediction

if __name__ == "__main__":
    print("=== Simple Rainfall Predictor ===")
    min_temp = float(input("Min temp (°C): "))
    max_temp = float(input("Max temp (°C): "))
    humidity = float(input("Humidity (%): "))
    wind_speed = float(input("Wind speed (km/h): "))
    pressure = float(input("Pressure (hPa): "))

    pred = predict_rainfall(min_temp, max_temp, humidity, wind_speed, pressure)
    print(f"Predicted rainfall (mm): {pred:.2f}")