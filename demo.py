"""Show how sums of shifted ReLUs turn piecewise-linear pieces into 'curves'.

A neuron's output ``ReLU(w . x + b)`` is just a ReLU shifted (by the bias)
and scaled (by the weights), so the last hidden layer of a network hands the
output a weighted sum of differently shifted ReLUs. This script makes that
concrete: it fits ``y = x^2`` with an increasing number of ReLU units, where
each unit is ``w_i * ReLU(x - b_i)``. The weights come from plain least
squares, so there is no training loop to tune — the point is purely visual:
more units means more bends, and the piecewise-linear fit starts to look
smooth.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def relu(x):
    return np.maximum(0.0, x)


def design_matrix(x, shifts):
    """Columns are shifted ReLU basis functions ReLU(x - b_i)."""
    return relu(x[:, None] - shifts[None, :])


def fit_relu_sum(x, y, n_units):
    """Least-squares weights for a sum of n shifted ReLUs (plus intercept)."""
    shifts = np.linspace(x.min(), x.max(), n_units, endpoint=False)
    basis = np.hstack([np.ones((x.size, 1)), design_matrix(x, shifts)])
    weights, *_ = np.linalg.lstsq(basis, y, rcond=None)
    return shifts, weights


def predict(x, shifts, weights):
    basis = np.hstack([np.ones((x.size, 1)), design_matrix(x, shifts)])
    return basis @ weights


def main():
    x = np.linspace(-2.0, 2.0, 400)
    target = x ** 2

    # 1. The approximation improves as ReLU units are added.
    unit_counts = [1, 2, 3, 5, 20, 100]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True, sharey=True)
    for ax, n in zip(axes.ravel(), unit_counts):
        shifts, weights = fit_relu_sum(x, target, n)
        approx = predict(x, shifts, weights)
        mse = float(np.mean((approx - target) ** 2))
        ax.plot(x, target, lw=2, label="target: $x^2$")
        ax.plot(x, approx, lw=2, ls="--", label=f"{n} ReLU unit(s)")
        ax.set_title(f"{n} unit(s)  |  MSE = {mse:.4f}")
        ax.legend(fontsize=8)
    fig.suptitle("A weighted sum of shifted ReLUs approximates a smooth curve")
    fig.tight_layout()
    fig.savefig("relu_approximation.png", dpi=150)
    print("Wrote relu_approximation.png")

    # 2. Each extra ReLU term adds exactly one more bend.
    fig2, ax2 = plt.subplots(figsize=(7, 5))
    ax2.plot(x, relu(x), label="ReLU(x)")
    ax2.plot(x, relu(x) + relu(x - 1), label="ReLU(x) + ReLU(x-1)")
    ax2.plot(x, relu(x) + relu(x - 1) + 0.5 * relu(x + 1),
             label="+ 0.5 ReLU(x+1)")
    ax2.set_title("Each extra ReLU term adds one more bend")
    ax2.legend()
    fig2.tight_layout()
    fig2.savefig("relu_bends.png", dpi=150)
    print("Wrote relu_bends.png")

    # 3. Numeric summary: error vs number of units.
    print("\nUnits ->  MSE against x^2 on [-2, 2]")
    for n in unit_counts:
        shifts, weights = fit_relu_sum(x, target, n)
        mse = float(np.mean((predict(x, shifts, weights) - target) ** 2))
        print(f"  {n:4d}  ->  {mse:.6f}")


if __name__ == "__main__":
    main()
