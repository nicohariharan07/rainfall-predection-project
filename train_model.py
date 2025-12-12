import os
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "rainfall_data.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)
MODEL_PATH = os.path.join(MODEL_DIR, "rainfall_model.pkl")

print("[INFO] Loading data from:", DATA_PATH)
df = pd.read_csv(DATA_PATH)

df = df.dropna()

feature_cols = ["min_temp", "max_temp", "humidity", "wind_speed", "pressure"]
target_col = "rainfall_mm"

X = df[feature_cols]
y = df[target_col]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print("\n[RESULTS] Model Evaluation")
print(f"MAE  : {mae:.3f}")
print(f"RMSE : {rmse:.3f}")

joblib.dump(model, MODEL_PATH)
print("\n[INFO] Model saved to:", MODEL_PATH)
print("[INFO] Training complete.")