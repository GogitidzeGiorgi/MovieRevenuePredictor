import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

"""
Movie Revenue Prediction (Pre-release) - Linear Regression with Gradient Descent

This script trains a linear regression model to predict log-scaled box-office revenue
(revenue_log) using only pre-release features (post-release signals like popularity and votes
are dropped to avoid leakage).

Inputs:
  - data/Training/train.csv
  - data/Training/val.csv
  - data/Training/test.csv

Outputs:
  - Prints training loss during optimization and plots the loss curve.
  - Prints tolerance-based accuracy on Train/Val/Test:
      "Within 5/10/15/20%" means predictions are within that relative error band in LOG space.
  - Plots Actual vs Predicted (log revenue) for the test set with the ideal y=x line.
"""

DROP_COLS =["revenue_log", "release_date", "popularity_log", "vote_count_log", "vote_average_linear"]
CHECKPOINTS = [0.05, 0.10, 0.15, 0.20]

def load_data(path):

    df = pd.read_csv(path)

    Y = df["revenue_log"].to_numpy().reshape(-1, 1)

    X = df.drop(columns=DROP_COLS)
    X = X.apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(dtype=float)
    X = np.c_[np.ones((X.shape[0], 1)), X] #Bias=1

    return X, Y

def model(X, Y, learning_rate, iteration):
    m = Y.shape[0]
    theta = np.zeros((X.shape[1], 1))
    cost_list = []

    for i in range(iteration):
        y_pred = X @ theta
        error = y_pred - Y

        cost = (1 / (2 * m)) * np.sum(np.square(error))

        d_theta = (1 / m) * (X.T @ error)
        theta = theta - learning_rate * d_theta
        
        cost_list.append(cost)

        if i % (iteration // 10) == 0:
            print("Cost :", cost)

    return theta, cost_list

def print_accuracy(type, Y, Y_pred):
    print(type + " Accuracy:")

    for point in CHECKPOINTS:
        error = np.abs((Y_pred - Y) / (Y + 0.00000001)) 
        within_range = (error <= point)
        accuracy = np.mean(within_range) * 100

        print("Within " + str((point*100)) + "%: " + str(accuracy) + "%")


X, Y = load_data('data/Training/train.csv')
X_val,  Y_val  = load_data("data/Training/val.csv")
X_test, Y_test = load_data("data/Training/test.csv")

iteration = 10000
learning_rate = 0.00001
theta, cost_list = model(X, Y, learning_rate = learning_rate, iteration = iteration)
rng = np.arange(iteration)

plt.figure()
plt.plot(rng, cost_list)
plt.xlabel("Iteration")
plt.ylabel("Cost")
plt.title("Training Loss")
plt.show()

Y_pred = X @ theta
Y_val_pred   = X_val @ theta
Y_test_pred  = X_test @ theta

print_accuracy("Train", Y, Y_pred)
print_accuracy("Val",   Y_val,   Y_val_pred)
print_accuracy("Test",  Y_test,  Y_test_pred)

plt.figure()
plt.scatter(Y_test, Y_test_pred, alpha=0.3, label="Test Data points (Actual vs Predicted)")

y_min = min(Y_test.min(), Y_test_pred.min())
y_max = max(Y_test.max(), Y_test_pred.max())
plt.plot([y_min, y_max], [y_min, y_max], linewidth=2, label="Ideal line (y = x)")

plt.xlabel("Actual Revenue (log-scaled)")
plt.ylabel("Predicted Revenue (log-scaled)")
plt.title("Actual vs Predicted")
plt.legend()
plt.show()
