import tkinter as tk
from tkinter import messagebox
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score

# Load boston housing dataset
boston = fetch_openml(name="boston", version=1, as_frame=True)
df = boston.frame

X = df.drop("MEDV", axis=1)
y = df["MEDV"]

# train-test-split to split the data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# standardise the data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Neural Network Model
model = MLPRegressor(
    hidden_layer_sizes=(128, 64, 32),
    activation='relu',
    solver='adam',
    max_iter=3000,
    learning_rate_init=0.001,
    random_state=42
)

model.fit(X_train_scaled, y_train)


# Model Accuracy 
y_pred = model.predict(X_test_scaled)
r2 = r2_score(y_test, y_pred)
print(f"Model Accuracy => {r2:.2f}")

# Data Visualisation
plt.scatter(X["RM"], y)
plt.xlabel("Average Rooms (RM)")
plt.ylabel("House Price")
plt.title("Rooms vs House Price")
plt.show()


#function to predict price
def predict_price():
    try:
        user_input = [
            float(entry_crim.get()),
            float(entry_zn.get()),
            float(entry_indus.get()),
            float(entry_chas.get()),
            float(entry_nox.get()),
            float(entry_rm.get()),
            float(entry_age.get()),
            float(entry_dis.get()),
            float(entry_rad.get()),
            float(entry_tax.get()),
            float(entry_ptratio.get()),
            float(entry_b.get()),
            float(entry_lstat.get())
        ]

        input_array = np.array(user_input).reshape(1, -1)
        input_scaled = scaler.transform(input_array)
        prediction = model.predict(input_scaled)

        result_label.config(
            text=f"Estimated House Price: ${prediction[0] * 1000:,.2f}"
        )

    except ValueError:
        messagebox.showerror("Error", "Please enter valid numeric values")


# GUI To take the inputs
root = tk.Tk()
root.title("House Price Prediction")
root.geometry("450x650")

tk.Label(
    root,
    text="House Price Predictor",
    font=("Arial", 16, "bold")
).pack(pady=10)


labels = [
    "CRIM", "ZN", "INDUS", "CHAS", "NOX", "RM",
    "AGE", "DIS", "RAD", "TAX", "PTRATIO", "B", "LSTAT"
]

entries = []

for label in labels:
    tk.Label(root, text=label).pack()
    entry = tk.Entry(root)
    entry.pack()
    entries.append(entry)

( entry_crim, entry_zn, entry_indus, entry_chas, entry_nox,
  entry_rm, entry_age, entry_dis, entry_rad, entry_tax,
  entry_ptratio, entry_b, entry_lstat  
) = entries


tk.Button(
    root,
    text="Predict Price",
    command=predict_price,
    bg="green",
    fg="white",
    font=("Arial", 12)
).pack(pady=15)


result_label = tk.Label(
    root,
    text="",
    font=("Arial", 12, "bold")
)
result_label.pack()

root.mainloop()


#sample inputs for checking working of project
# CRIM = 0.1
# ZN = 18
# INDUS = 2.3
# CHAS = 0
# NOX = 0.45
# RM = 6.5
# AGE = 45
# DIS = 4.0
# RAD = 3
# TAX = 300
# PTRATIO = 15
# B = 390
# LSTAT = 10
