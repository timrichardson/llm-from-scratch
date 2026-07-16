"""The simplest possible neural network: a single learned weight.

Goal: discover the hidden rule y = 2*x from three examples. The model starts
knowing nothing (w = 0) and uses three ideas -- shared by EVERY neural network,
including the word2vec CBOW model -- to figure out that w should be 2:

  forward propagation : use the current weight to make a prediction
  loss                : measure how wrong that prediction is
  backpropagation     : work out which direction to nudge the weight

No third-party libraries are used. The few list operations we need are defined
just below, so everything that happens is plain Python you can step through.
"""
from typing import Final


def mean(values: list[float]) -> float:
    # Arithmetic mean of a list of numbers.
    return sum(values) / len(values)


def subtract(a: list[float], b: list[float]) -> list[float]:
    # Element-wise subtraction of two equal-length lists.
    return [ai - bi for ai, bi in zip(a, b)]


def multiply(a: list[float], b: list[float]) -> list[float]:
    # Element-wise multiplication of two equal-length lists.
    return [ai * bi for ai, bi in zip(a, b)]


def scale(factor: float, values: list[float]) -> list[float]:
    # Multiply every element of a list by the same scalar.
    return [factor * v for v in values]


# Three example data points. The "true rule" hidden in the data is y = 2*x.
# The model does NOT know the 2; it has to learn it. Marked Final: these are the
# fixed training data and never change -- only w is learned.
x: Final[list[float]] = [1.0, 2.0, 3.0]
y_true: Final[list[float]] = [2.0, 4.0, 6.0]

# The single learned weight. We start at 0, meaning "I have no idea yet".
w: float = 0.0
learning_rate: Final[float] = 0.05

print("epoch |   w    |          predictions          |  loss  | gradient")
print("-" * 70)

for epoch in range(60):
    # ---- FORWARD PROPAGATION ---------------------------------------------
    # Run the input through the model to get a prediction. For one weight this
    # is just multiply each input by w. In a bigger network this is the chain
    # of operations that turns input into output.
    y_pred = scale(w, x)

    # ---- LOSS ------------------------------------------------------------
    # Mean squared error: the average squared gap between prediction and truth.
    # Squaring does two jobs: makes every error positive (so they don't cancel)
    # and punishes large errors more than small ones.
    #   loss = 0  -> perfect predictions
    #   loss big -> predictions are far off
    error = subtract(y_pred, y_true)
    loss = mean(multiply(error, error))

    # ---- BACKPROPAGATION -------------------------------------------------
    # The gradient: how fast the loss changes as we change w. By the chain rule
    # of calculus,  d(loss)/d(w) = mean( 2 * (w*x - y) * x ).
    #   gradient < 0  -> increasing w would lower the loss
    #   gradient > 0  -> decreasing w would lower the loss
    # (In a deep network this same idea is applied layer by layer from the loss
    # backwards -- which is why it's called BACK-propagation.)
    gradient = 2 * mean(multiply(error, x))

    # Snapshot before we change anything, so each row describes one epoch.
    if epoch % 5 == 0 or epoch == 59:
        preds = "  ".join(f"{v:5.2f}" for v in y_pred)
        print(f"{epoch:5d} | {w:6.3f} | {preds} | {loss:6.3f} | {gradient:8.3f}")

    # ---- GRADIENT-DESCENT UPDATE -----------------------------------------
    # Move w a small step OPPOSITE the gradient. Repeat this loop and w crawls
    # toward whatever value makes the loss smallest.
    w -= learning_rate * gradient

print()
print(f"Learned w = {w:.3f}   (the true value was 2.0)")
