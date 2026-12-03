
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. XOR DATASET
# ==========================================

X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
], dtype=float)

y = np.array([
    [0],
    [1],
    [1],
    [0]
], dtype=float)


# ==========================================
# 2. ACTIVATION FUNCTIONS
# ==========================================

def relu(x):
    return np.maximum(0, x)


def sigmoid(x):
    x = np.clip(x, -500, 500)
    return 1 / (1 + np.exp(-x))


def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


# ==========================================
# 3. LOSS FUNCTIONS
# ==========================================

def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)


def cross_entropy(y_true, y_pred):
    eps = 1e-12
    y_pred = np.clip(y_pred, eps, 1 - eps)

    return -np.mean(
        y_true * np.log(y_pred)
        + (1 - y_true) * np.log(1 - y_pred)
    )


# Test activation and loss functions
test = np.array([2.0, 1.0, 0.11])

print("ReLU:", relu(test))
print("Sigmoid:", sigmoid(test))
print("Softmax:", softmax(test))

print("MSE:", mse(
    np.array([1.0, 0.0]),
    np.array([0.8, 0.2])
))

print("Cross Entropy:", cross_entropy(
    np.array([[1.0], [0.0]]),
    np.array([[0.8], [0.2]])
))


# ==========================================
# 4. INITIALIZE 2-4-1 NEURAL NETWORK
# ==========================================

def initialize_parameters(seed=42):
    np.random.seed(seed)

    W1 = np.random.randn(2, 4) * np.sqrt(2 / 2)
    b1 = np.zeros((1, 4))

    W2 = np.random.randn(4, 1) * np.sqrt(2 / 4)
    b2 = np.zeros((1, 1))

    return W1, b1, W2, b2


# ==========================================
# 5. FORWARD PROPAGATION
# ==========================================

def forward(X, W1, b1, W2, b2):
    Z1 = X @ W1 + b1
    A1 = relu(Z1)

    Z2 = A1 @ W2 + b2
    A2 = sigmoid(Z2)

    return Z1, A1, Z2, A2


# ==========================================
# 6. BACKPROPAGATION
# ==========================================

def backward(X, y, Z1, A1, A2, W2):
    m = X.shape[0]

    # Sigmoid + binary cross entropy
    dZ2 = (A2 - y) / m

    dW2 = A1.T @ dZ2
    db2 = np.sum(dZ2, axis=0, keepdims=True)

    dA1 = dZ2 @ W2.T
    dZ1 = dA1 * (Z1 > 0)

    dW1 = X.T @ dZ1
    db1 = np.sum(dZ1, axis=0, keepdims=True)

    return dW1, db1, dW2, db2


# ==========================================
# 7. TRAINING FUNCTION
# ==========================================

def train_network(X, y, learning_rate=0.5, epochs=5000):
    W1, b1, W2, b2 = initialize_parameters()

    losses = []

    for epoch in range(epochs):

        # Forward pass
        Z1, A1, Z2, A2 = forward(
            X, W1, b1, W2, b2
        )

        # Calculate loss
        loss = cross_entropy(y, A2)
        losses.append(loss)

        # Backward pass
        dW1, db1, dW2, db2 = backward(
            X, y, Z1, A1, A2, W2
        )

        # Update weights
        W1 -= learning_rate * dW1
        b1 -= learning_rate * db1

        W2 -= learning_rate * dW2
        b2 -= learning_rate * db2

    return W1, b1, W2, b2, losses


# ==========================================
# 8. TRAIN WITH LEARNING RATE 0.5
# ==========================================

W1, b1, W2, b2, losses = train_network(
    X, y,
    learning_rate=0.5,
    epochs=5000
)

Z1, A1, Z2, predictions = forward(
    X, W1, b1, W2, b2
)

print("\nFinal Predictions:")

for i in range(len(X)):
    print(
        X[i],
        "Prediction:", predictions[i][0],
        "Class:", int(predictions[i][0] >= 0.5),
        "Actual:", int(y[i][0])
    )

print("\nFinal Loss:", losses[-1])


# ==========================================
# 9. PLOT MAIN LOSS CURVE
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(losses)

plt.title("XOR Neural Network Training Loss")
plt.xlabel("Epochs")
plt.ylabel("Binary Cross Entropy Loss")
plt.grid(True)

plt.show()


# ==========================================
# 10. COMPARE LEARNING RATES
# ==========================================

learning_rates = [0.01, 0.5, 5]

plt.figure(figsize=(10, 6))

for lr in learning_rates:

    _, _, _, _, lr_losses = train_network(
        X, y,
        learning_rate=lr,
        epochs=5000
    )

    plt.plot(lr_losses, label=f"Learning Rate = {lr}")

plt.title("Learning Rate Comparison")
plt.xlabel("Epochs")
plt.ylabel("Binary Cross Entropy Loss")
plt.legend()
plt.grid(True)

plt.ylim(0, 2)

plt.show()


# ==========================================
# 11. MANUAL GRADIENT CALCULATION
# ==========================================

w = 1
x = 2
b = 0
t = 10

# Function: (wx + b - t)^2

prediction = w * x + b
error = prediction - t

loss = error ** 2

dw = 2 * error * x
db = 2 * error

print("\nManual Gradient Calculation")

print("Prediction:", prediction)
print("Loss:", loss)
print("Gradient dw:", dw)
print("Gradient db:", db)


# ==========================================
# 12. VERIFY USING PYTORCH AUTOGRAD
# ==========================================

import torch

w_torch = torch.tensor(
    1.0, requires_grad=True
)

b_torch = torch.tensor(
    0.0, requires_grad=True
)

x_torch = torch.tensor(2.0)
t_torch = torch.tensor(10.0)

loss_torch = (
    w_torch * x_torch + b_torch - t_torch
) ** 2

loss_torch.backward()

print("\nPyTorch Autograd Verification")

print("Loss:", loss_torch.item())
print("Gradient dw:", w_torch.grad.item())
print("Gradient db:", b_torch.grad.item())
