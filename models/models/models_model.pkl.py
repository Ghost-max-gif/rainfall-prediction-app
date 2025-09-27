# predict.py
import joblib
import numpy as np

# -------------------------------
# Step 1: Load saved model
# -------------------------------
model_path = 'models/rainfall_model.pkl'
model = joblib.load(model_path)
print("Model loaded successfully!")

# -------------------------------
# Step 2: Define month to predict
# -------------------------------
# Example: predict for March (month=3)
month = 3
X_pred = np.array([[month]])

# -------------------------------
# Step 3: Predict rainfall
# -------------------------------
predicted_rainfall = model.predict(X_pred)
print(f"Predicted rainfall for month {month}: {predicted_rainfall[0]:.2f} mm")

# -------------------------------
# Step 4: Predict multiple months (optional)
# -------------------------------
months = np.array(range(1,13)).reshape(-1,1)
predictions = model.predict(months)
print("Predicted rainfall for all 12 months:")
for m, rain in zip(range(1,13), predictions):
    print(f"Month {m}: {rain:.2f} mm")
