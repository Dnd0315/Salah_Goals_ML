import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.metrics import mean_squared_error
from sklearn.metrics import accuracy_score
import utils

np.set_printoptions(precision=2)

file_path = "input/Salah_all_PL_matches.csv"

# Load the latest version
df = pd.read_csv(file_path)
# Prétraitement simple
df = df[['goals','shots','xG']].dropna()
# Séparer les features et la cible
X = df.drop(columns=['goals'])
y = df['goals']

print(f"The shape of the set(input) before is: : {X.shape}")
print(X[:5])

# Split en train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Split en test/cv
#X_cv, X_test, y_cv, y_test = train_test_split(X_, y_, test_size=0.5, random_state=42)

#del X_, y_

print(f"The shape of the training set(input) is: : {X_train.shape}")
print(X_train[:5])
#print(f"The shape of the training set(target) is: : {y_train.shape}")
#print(f"The shape of the cross validation set(input) is: : {X_cv.shape}")
#print(f"The shape of the cross validation set(target) is: : {y_cv.shape}")
#print(f"The shape of the test set(input) is: : {X_test.shape}")
#print(f"The shape of the training set(target) is: : {y_test.shape}")

#utils.plot_train_cv_test(X_train, y_train, X_cv, y_cv, X_test, y_test,title="input vs. target with cross validation")

# Initialize the class
model = LinearRegression()
# Train the model
model.fit(X_train, y_train)
# Feed the scaled training set and get the predictions
yhat = model.predict(X_train)
# Use scikit-learn's utility function and divide by 2
print(f"training MSE (using sklearn function): {mean_squared_error(y_train, yhat) / 2}")
# Feed the scaled cross validation set
#yhat = model.predict(X_cv)
# Use scikit-learn's utility function and divide by 2
#print(f"Cross validation MSE: {mean_squared_error(y_cv, yhat) / 2}")

# Instantiate the class to make polynomial features
#poly = PolynomialFeatures(degree=2, include_bias=False)
# Compute the number of features and transform the training set
##X_train_mapped = poly.fit_transform(X_train)
#print(f"The shape of the training set(input) after mapped is: : {X_train_mapped.shape}")
#print(X_train_mapped[:5])
# Instantiate the class
#scaler_poly = StandardScaler()
# Compute the mean and standard deviation of the training set then transform it
#X_train_mapped_scaled = scaler_poly.fit_transform(X_train_mapped)
#print(f"The shape of the training set(input) after sclaed is: : {X_train_mapped_scaled.shape}")
#print(X_train_mapped_scaled[:5])
# Initialize the class
#model = LinearRegression()
# Train the model
#model.fit(X_train_mapped_scaled, y_train )
# Compute the training MSE
#yhat = model.predict(X_train_mapped_scaled)
#print(f"Training MSE: {mean_squared_error(y_train, yhat) / 2}")
# Add the polynomial features to the cross validation set
#X_cv_mapped = poly.transform(X_cv)
# Scale the cross validation set using the mean and standard deviation of the training set
#X_cv_mapped_scaled = scaler_poly.transform(X_cv_mapped)
# Compute the cross validation MSE
#yhat = model.predict(X_cv_mapped_scaled)
#print(f"Cross validation MSE: {mean_squared_error(y_cv, yhat) / 2}")

# Add polynomial features to the test set
#X_test_mapped = poly.transform(X_test)
# Scale the test set
#X_test_mapped_scaled = scaler_poly.transform(X_test_mapped)
# Compute the test MSE
yhat = model.predict(X_test)
print(f"The shape of the test set(input) is: : {X_test.shape}")
test_mse = mean_squared_error(y_test, yhat) / 2

print(f"Test MSE: {test_mse:.2f}")

# Sauvegarde du modèle
joblib.dump(model, "salah_model.pkl")

