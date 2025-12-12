# Rainfall Prediction ML Project

## Structure

```text
Rainfall_Prediction_Project_v2/
├── data/
│   └── rainfall_data.csv
├── models/
└── src/
    ├── train_model.py
    └── predict.py
```

## How to run

1. Create virtual env (optional) and install:
   ```bash
   pip install scikit-learn pandas joblib numpy
   ```

2. Train the model:
   ```bash
   python src/train_model.py
   ```

3. Run prediction:
   ```bash
   python src/predict.py
   ```