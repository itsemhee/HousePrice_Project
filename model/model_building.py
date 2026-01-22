import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

# 1. Load the dataset
# Make sure train.csv is in the same folder as this script
df = pd.read_csv('train.csv')

# 2. Feature Selection (Selecting 6 from the recommended 9)
features = ['OverallQual', 'GrLivArea', 'GarageCars', 'TotalBsmtSF', 'FullBath', 'YearBuilt']
X = df[features]
y = df['SalePrice']

# 3. Data Preprocessing
# a. Handling missing values (filling with 0 or mean)
X = X.fillna(X.mean())

# 4. Split data into Training (80%) and Testing (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Implement Random Forest Regressor
model = RandomForestRegressor(n_estimators=100, random_state=42)

# 6. Train the model
model.fit(X_train, y_train)

# 7. Evaluate the model
import numpy as np # Add this at the top of your file
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = np.sqrt(mse) # Square root of MSE gives RMSE
r2 = r2_score(y_test, predictions)

print(f"Model Training Complete!")
print(f"R² Score: {r2:.4f}")
print(f"Mean Absolute Error (MAE): ${mae:,.2f}")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"Root Mean Squared Error (RMSE): ${rmse:,.2f}")

# 8. Save the trained model to disk
# This creates the .pkl file needed for your Web GUI
joblib.dump(model, 'house_price_model.pkl')
print("Model saved as house_price_model.pkl")