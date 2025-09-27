# predict.py
import joblib
import numpy as np

# -------------------------------
# Step 1: Load saved model
# -------------------------------
model_path = 'rainfall_model.pkl'  # file should be in the same folder as this script
model = joblib.load(model_path)
print("Model loaded successfully!")

# -------------------------------
# Step 2: Predict rainfall for a specific month
# -------------------------------
# Example: March
month = 3
X_pred = np.array([[month]])
predicted_rainfall = model.predict(X_pred)
print(f"Predicted rainfall for month {month}: {predicted_rainfall[0]:.2f} mm")

# -------------------------------
# Step 3: Predict all 12 months (optional)
# -------------------------------
months = np.array(range(1,13)).reshape(-1,1)
predictions = model.predict(months)
print("Predicted rainfall for all 12 months:")
for m, rain in zip(range(1,13), predictions):
    print(f"Month {m}: {rain:.2f} mm")
