import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

print("Program Started")

# -----------------------------
# Read Dataset
# -----------------------------
df = pd.read_csv("sales_prediction.csv")

print("\nDataset:")
print(df)

# -----------------------------
# Dataset Summary
# -----------------------------
print("\nDataset Summary:")
print(df.describe())

# -----------------------------
# Features and Target
# -----------------------------
X = df[
    [
        "Marketing_Spend",
        "Employees",
        "Previous_Sales"
    ]
]

y = df["Sales"]

# -----------------------------
# Split Data
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------
# Train Model
# -----------------------------
model = LinearRegression()

model.fit(X_train, y_train)

# -----------------------------
# Prediction
# -----------------------------
predictions = model.predict(X_test)

# -----------------------------
# Evaluation
# -----------------------------
r2 = r2_score(y_test, predictions)

mae = mean_absolute_error(
    y_test,
    predictions
)

print("\nModel Evaluation")
print("R2 Score:", r2)
print("MAE:", mae)

# -----------------------------
# Graph
# -----------------------------
plt.figure(figsize=(8,5))

plt.plot(
    y_test.values,
    marker="o",
    linewidth=2,
    label="Actual Sales"
)

plt.plot(
    predictions,
    marker="o",
    linewidth=2,
    label="Predicted Sales"
)

plt.title("Actual vs Predicted Sales")

plt.xlabel("Data Points")
plt.ylabel("Sales")

plt.grid(True)

plt.legend()

plt.tight_layout()

# Save Graph
plt.savefig("prediction_graph.png")

plt.close()

print("\nPrediction Graph Saved Successfully")
print("Project Completed")