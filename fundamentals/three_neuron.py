"""A tiny neural network with one hidden layer of 3 neurons.

Why a hidden layer? The single-neuron model could only learn y = w*x -- a
straight line through the origin. It is physically incapable of bending. To fit
something curved like y = x^2 we need two extra ingredients:

  1. several neurons in a "hidden" layer, and
  2. a nonlinearity (ReLU) applied to each, so the network can combine straight
     pieces into a curve.

Architecture (for one input xi):

    xi (1 number)
        |-- W1[j]*xi + b1[j]  ->  z1[j]  (pre-activation)   for j in 0,1,2
        |-- relu(z1[j])       ->  a1[j]  (activation)
        |-- sum_j W2[j]*a1[j] + b2  ->  y_pred  (output)

Weights are now ARRAYS, so each gets its own gradient -- the idea from
single_neuron.py, scaled up. Backpropagation applies the chain rule across both
layers. Only the Python standard library is used.
"""
import random
from typing import Final


def relu(z: float) -> float:
    # Rectified Linear Unit: the simplest nonlinearity. It outputs z when z is
    # positive and 0 otherwise. This "bend" at 0 is what lets the network curve;
    # without a nonlinearity, stacking layers would still only produce lines.
    return z if z > 0.0 else 0.0


def relu_grad(z: float) -> float:
    # Derivative of ReLU: 1 for positive inputs, 0 for negative. (At exactly 0
    # we pick 0.) This is the local gradient that backprop multiplies by.
    return 1.0 if z > 0.0 else 0.0


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


# Training data: 5 points sampled from y = x^2. No straight line can fit this.
x: Final[list[float]] = [0.0, 1.0, 2.0, 3.0, 4.0]
y_true: Final[list[float]] = [0.0, 1.0, 4.0, 9.0, 16.0]

HIDDEN: Final[int] = 3          # number of neurons in the hidden layer
LEARNING_RATE: Final[float] = 0.01
EPOCHS: Final[int] = 5000
SEED: Final[int] = 0

random.seed(SEED)
# Layer 1: input (1 feature) -> HIDDEN neurons. One weight + one bias each.
W1: list[float] = [random.uniform(-0.5, 0.5) for _ in range(HIDDEN)]
b1: list[float] = [0.0 for _ in range(HIDDEN)]
# Layer 2: HIDDEN neurons -> 1 output. One weight per neuron + one bias.
W2: list[float] = [random.uniform(-0.5, 0.5) for _ in range(HIDDEN)]
b2: float = 0.0

print("Architecture: 1 input ->", HIDDEN, "ReLU neurons -> 1 output")
print(f"Parameters: {len(W1) + len(b1) + len(W2) + 1} "
      f"({len(W1)} W1 + {len(b1)} b1 + {len(W2)} W2 + 1 b2)")
print()
print("epoch |  loss   |          predictions vs true")
print("-" * 60)

predictions: list[float] = [0.0] * len(x)

for epoch in range(EPOCHS):
    # Gradient accumulators, zeroed at the start of each epoch (batch gradient
    # descent: we sum each weight's gradient over ALL samples, then average).
    grad_W1 = [0.0] * HIDDEN
    grad_b1 = [0.0] * HIDDEN
    grad_W2 = [0.0] * HIDDEN
    grad_b2 = 0.0
    total_loss = 0.0

    for i in range(len(x)):
        xi = x[i]
        yi = y_true[i]

        # ---- FORWARD PROPAGATION ----------------------------------------
        # Layer 1: turn the input into 3 pre-activations, then ReLU them.
        z1 = [W1[j] * xi + b1[j] for j in range(HIDDEN)]
        a1 = [relu(z) for z in z1]
        # Layer 2: weighted sum of the 3 activations + bias -> one prediction.
        y_pred = sum(W2[j] * a1[j] for j in range(HIDDEN)) + b2
        predictions[i] = y_pred

        error = y_pred - yi
        loss = error * error
        total_loss += loss

        # ---- BACKWARD PROPAGATION (chain rule, sample by sample) ---------
        # Start from the loss and move backward, multiplying local gradients.
        dloss = 2.0 * error                       # d(loss_i)/d(y_pred)

        # --- gradients for the OUTPUT layer (W2, b2) ---
        for j in range(HIDDEN):
            grad_W2[j] += dloss * a1[j]           # chain through the sum
        grad_b2 += dloss

        # --- propagate the error back into the hidden layer ---
        # d(loss)/d(a1[j]) flows through W2[j], then through ReLU.
        for j in range(HIDDEN):
            da1 = dloss * W2[j]
            dz1 = da1 * relu_grad(z1[j])
            grad_W1[j] += dz1 * xi                # chain back to the input
            grad_b1[j] += dz1

    # Average the accumulated gradients (matches MSE = mean over samples).
    n = len(x)
    for j in range(HIDDEN):
        grad_W1[j] /= n
        grad_b1[j] /= n
        grad_W2[j] /= n
    grad_b2 /= n
    total_loss /= n

    # ---- GRADIENT-DESCENT UPDATE (each weight by its own gradient) ------
    for j in range(HIDDEN):
        W1[j] -= LEARNING_RATE * grad_W1[j]
        b1[j] -= LEARNING_RATE * grad_b1[j]
        W2[j] -= LEARNING_RATE * grad_W2[j]
    b2 -= LEARNING_RATE * grad_b2

    if epoch % 500 == 0 or epoch == EPOCHS - 1:
        preds = "  ".join(f"{p:5.2f}" for p in predictions)
        print(f"{epoch:5d} | {total_loss:6.3f} | {preds}")

print()
print("Final fit (prediction vs true):")
for i in range(len(x)):
    print(f"  x={x[i]:.0f}  pred={predictions[i]:6.3f}  true={y_true[i]:.0f}")
print()
print("Learned weights:")
print(f"  W1 = {[round(w, 3) for w in W1]}")
print(f"  b1 = {[round(b, 3) for b in b1]}")
print(f"  W2 = {[round(w, 3) for w in W2]}")
print(f"  b2 = {round(b2, 3)}")
