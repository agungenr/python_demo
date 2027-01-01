
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import json
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# 1. Load the dataset
df = pd.read_csv("ml_network_data.csv")

print("Dataset preview:")
print(df.head())
print("\nTotal samples:", len(df))

# 2. Define the feature and target
X = df[["rssi_dbm"]]
y = df["throughput_mbps"]

# 3. Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# 4. Train the model
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Evaluate the model
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation")
print(f"MAE       : {mae:.2f} Mbps")
print(f"R-squared : {r2:.4f}")
print(f"Slope     : {model.coef_[0]:.4f}")
print(f"Intercept : {model.intercept_:.4f}")

# 6. Predict throughput for a new RSSI value
new_rssi = -70

X_new = pd.DataFrame({
    "rssi_dbm": [new_rssi]
})

prediction = model.predict(X_new)[0]

print("\nThroughput Prediction")
print(f"Input RSSI : {new_rssi} dBm")
print(f"Prediction : {prediction:.2f} Mbps")

# 7. Create the output directory
os.makedirs("static", exist_ok=True)

# 8. Plot the regression line
X_line = pd.DataFrame({
    "rssi_dbm": np.linspace(X.min().iloc[0],
                           X.max().iloc[0], 100)
})

y_line = model.predict(X_line)

plt.figure(figsize=(8, 5))
plt.scatter(X["rssi_dbm"], y,
            color="steelblue", alpha=0.6,
            label="Network data")
plt.plot(X_line["rssi_dbm"], y_line,
         color="red", linewidth=2,
         label="Regression line")

plt.xlabel("RSSI (dBm)")
plt.ylabel("Throughput (Mbps)")
plt.title("RSSI vs. Network Throughput")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("static/regression.png", dpi=150)
plt.close()

# 9. Plot actual vs. predicted values
lower = min(y_test.min(), y_pred.min())
upper = max(y_test.max(), y_pred.max())

plt.figure(figsize=(8, 5))
plt.scatter(y_test, y_pred,
            color="steelblue", alpha=0.7)
plt.plot([lower, upper], [lower, upper],
         "r--", label="Perfect prediction")

plt.xlabel("Actual Throughput (Mbps)")
plt.ylabel("Predicted Throughput (Mbps)")
plt.title("Actual vs. Predicted Throughput")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("static/actual_vs_predicted.png", dpi=150)
plt.close()

# 10. Save the trained model
joblib.dump(model, "model.joblib")

# 11. Save evaluation metrics for Flask
results = {
    "mae": float(mae),
    "r2": float(r2),
    "slope": float(model.coef_[0]),
    "intercept": float(model.intercept_),
    "total_samples": len(df),
    "training_samples": len(X_train),
    "testing_samples": len(X_test)
}

with open("results.json", "w") as f:
    json.dump(results, f, indent=4)

print("\nModel and evaluation results saved.")
print("Visualization files generated successfully.")

