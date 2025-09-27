# train_model.py
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import joblib

# -------------------------------
# Step 0: Folder setup
# -------------------------------
os.makedirs('models', exist_ok=True)  # create folder to save model
os.makedirs('data', exist_ok=True)    # ensure data folder exists

# -------------------------------
# Step 1: Load dataset
# -------------------------------
data_path = 'D:/project_rainfall/data/district wise rainfall normal.csv'  # put your CSV here
if not os.path.exists(data_path):
    raise FileNotFoundError(f"Dataset not found at {data_path}")

data = pd.read_csv(data_path)
print("Dataset loaded successfully!")
print("Columns:", data.columns)

# -------------------------------
# Step 2: Reshape monthly data
# -------------------------------
monthly_cols = ['JAN','FEB','MAR','APR','MAY','JUN','JUL','AUG','SEP','OCT','NOV','DEC']
df = data.melt(id_vars=['STATE_UT_NAME','DISTRICT'], value_vars=monthly_cols,
               var_name='Month', value_name='Rainfall')

# Map month names to numbers
month_map = {'JAN':1,'FEB':2,'MAR':3,'APR':4,'MAY':5,'JUN':6,
             'JUL':7,'AUG':8,'SEP':9,'OCT':10,'NOV':11,'DEC':12}
df['Month'] = df['Month'].map(month_map)

# Optional: fill missing rainfall values
df['Rainfall'] = df['Rainfall'].fillna(method='ffill')

print("Data preprocessing done!")
print(df.head())

# -------------------------------
# Step 3: Train model
# -------------------------------
# For simplicity: predict rainfall based on Month
X = df[['Month']]
y = df['Rainfall']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

print("Model trained successfully!")

# -------------------------------
# Step 4: Save model
# -------------------------------
model_path = 'models/rainfall_model.pkl'
joblib.dump(model, model_path)
print(f"Model saved at {model_path}")

# -------------------------------
# Step 5: Example prediction
# -------------------------------
import numpy as np
future_months = np.array(range(1,13)).reshape(-1,1)
predictions = model.predict(future_months)
print("Predicted rainfall for next 12 months:")
print(predictions)


# train_model.py
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import joblib
import numpy as np

# -------------------------------
# Step 0: Setup folders
# -------------------------------
# Create folders if they don't exist
os.makedirs('models', exist_ok=True)
os.makedirs('data', exist_ok=True)

# -------------------------------
# Step 1: Load dataset
# -------------------------------
# Put your CSV in "D:\project_rainfall\data\" or current folder's "data" folder
data_path = r"D:\project_rainfall\data\district wise rainfall normal.csv"

if not os.path.exists(data_path):
    raise FileNotFoundError(f"Dataset not found at {data_path}")

data = pd.read_csv(data_path)
print("Dataset loaded successfully!")
print("Columns:", data.columns)

# -------------------------------
# Step 2: Reshape monthly data
# -------------------------------
monthly_cols = ['JAN','FEB','MAR','APR','MAY','JUN','JUL','AUG','SEP','OCT','NOV','DEC']
df = data.melt(id_vars=['STATE_UT_NAME','DISTRICT'], value_vars=monthly_cols,
               var_name='Month', value_name='Rainfall')

# Map month names to numbers
month_map = {'JAN':1,'FEB':2,'MAR':3,'APR':4,'MAY':5,'JUN':6,
             'JUL':7,'AUG':8,'SEP':9,'OCT':10,'NOV':11,'DEC':12}
df['Month'] = df['Month'].map(month_map)

# Fill missing values
df['Rainfall'] = df['Rainfall'].fillna(method='ffill')

print("Data preprocessing done!")
print(df.head())

# -------------------------------
# Step 3: Train model
# -------------------------------
# For simplicity: predict rainfall using month number
X = df[['Month']]
y = df['Rainfall']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

print("Model trained successfully!")

# -------------------------------
# Step 4: Save model
# -------------------------------
model_path = os.path.join('models', 'rainfall_model.pkl')
joblib.dump(model, model_path)
print(f"Model saved at {model_path}")

# -------------------------------
# Step 5: Predict next 12 months (example)
# -------------------------------
future_months = np.array(range(1,13)).reshape(-1,1)
predictions = model.predict(future_months)
print("Predicted rainfall for next 12 months:")
for month, rain in zip(range(1,13), predictions):
    print(f"Month {month}: {rain:.2f} mm")

