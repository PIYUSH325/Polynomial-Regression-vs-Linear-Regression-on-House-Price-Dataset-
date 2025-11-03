# 🏡 Polynomial Regression vs Linear Regression on House Price Dataset

# Step 1: Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, LabelEncoder, StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

# Step 2: Load dataset
data = pd.read_csv("data.csv")
print("Dataset Loaded Successfully!\n")

# Step 3: Encode categorical variables
categorical_cols = ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 
                    'airconditioning', 'prefarea', 'furnishingstatus']

data_encoded = data.copy()
for col in categorical_cols:
    le = LabelEncoder()
    data_encoded[col] = le.fit_transform(data_encoded[col])

# Step 4: Define features and target
X = data_encoded.drop('price', axis=1)
y = data_encoded['price']

# Step 5: Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 6: Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Step 7: Linear Regression
linear_reg = LinearRegression()
linear_reg.fit(X_train_scaled, y_train)
y_pred_linear = linear_reg.predict(X_test_scaled)
r2_linear = r2_score(y_test, y_pred_linear)
mse_linear = mean_squared_error(y_test, y_pred_linear)
accuracy_linear = r2_linear * 100

# Step 8: Polynomial Regression
poly = PolynomialFeatures(degree=2, include_bias=False)
X_train_poly = poly.fit_transform(X_train_scaled)
X_test_poly = poly.transform(X_test_scaled)

poly_reg = LinearRegression()
poly_reg.fit(X_train_poly, y_train)
y_pred_poly = poly_reg.predict(X_test_poly)
r2_poly = r2_score(y_test, y_pred_poly)
mse_poly = mean_squared_error(y_test, y_pred_poly)
accuracy_poly = r2_poly * 100
# Step 9: Model Evaluation
print("🔹 Linear Regression Performance:")
print("R² Score:", r2_score(y_test, y_pred_linear))
print("MSE:", mean_squared_error(y_test, y_pred_linear))
print(f"Accuracy: {accuracy_linear:.2f}%")

print("\n🔹 Polynomial Regression Performance:")
print("R² Score:", r2_score(y_test, y_pred_poly))
print("MSE:", mean_squared_error(y_test, y_pred_poly))
print(f"Accuracy: {accuracy_poly:.2f}%")

# Step 10: Comparison Visualization
plt.figure(figsize=(7, 5))
plt.bar(['Linear Regression', 'Polynomial Regression'],
        [r2_score(y_test, y_pred_linear), r2_score(y_test, y_pred_poly)],
        color=['skyblue', 'salmon'])
plt.title("Model Comparison (R² Score)")
plt.ylabel("R² Score")
plt.show()

# 🌈 Step 11: Visualizing Straight Line vs Non-Linearity
# We'll use only one feature (e.g., 'area') to visualize
feature_name = 'area'

# Take one column and reshape for fitting
X_single = data_encoded[[feature_name]].values
y_single = data_encoded['price'].values

# Linear Regression (1 feature)
lin_reg_single = LinearRegression()
lin_reg_single.fit(X_single, y_single)
y_pred_lin_single = lin_reg_single.predict(X_single)

# Polynomial Regression (1 feature)
poly_vis = PolynomialFeatures(degree=3)
X_poly_single = poly_vis.fit_transform(X_single)
poly_reg_single = LinearRegression()
poly_reg_single.fit(X_poly_single, y_single)
y_pred_poly_single = poly_reg_single.predict(X_poly_single)

# Sort values for smoother curve
sort_index = np.argsort(X_single[:, 0])
X_sorted = X_single[sort_index]
y_lin_sorted = y_pred_lin_single[sort_index]
y_poly_sorted = y_pred_poly_single[sort_index]

plt.figure(figsize=(8, 6))
plt.scatter(X_single, y_single, color='gray', label='Actual Data')
plt.plot(X_sorted, y_lin_sorted, color='green', label='Linear Regression (Straight Line)')
plt.plot(X_sorted, y_poly_sorted, color='red', label='Polynomial Regression (Curved Line)')
plt.title(f"Linear vs Polynomial Regression Fit ({feature_name} vs Price)")
plt.xlabel(feature_name)
plt.ylabel("Price")
plt.legend()
plt.show()

# Step 12: Conclusion
if r2_score(y_test, y_pred_poly) > r2_score(y_test, y_pred_linear):
    print("\n✅ Polynomial Regression performs better — captures non-linear relationships.")
else:
    print("\nℹ️ Linear Regression performs equally or better — data might be mostly linear.")

if r2_score(y_test, y_pred_poly) > r2_score(y_test, y_pred_linear):
    print("\nPolynomial Regression performs better for this dataset.")
else:
    print("\nLinear Regression performs better or equally well.")
    
print("\n--- Project Completed Successfully ---")