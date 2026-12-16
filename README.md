# How ReLU networks approximate curves

A single rectified linear unit (ReLU) has one bend. Combining shifted
units creates a piecewise-linear curve with multiple bends. The demo
fits $`y=x^2`$ using 1, 2, 3, 5, 20 and 100 units.

```math
\hat y(x)=w_0+\sum_{i=1}^{n}w_i\max(0,x-b_i)
```

The shifts $`b_i`$ are spaced across the input interval. Ordinary least
squares fits the weights and intercept. Compare the plotted curves with
the mean squared error printed for each model size.

![How ReLU networks approximate curves · Architecture and data flow](docs/architecture.svg)

## Code map

| File | Responsibility |
| --- | --- |
| `demo.py` | Everything: ReLU basis construction, least-squares fit, both plots, and the MSE-vs-units table. |
| `requirements.txt` | numpy + matplotlib. |

## Run it

```bash
pip install -r requirements.txt
python demo.py
```

Outputs (gitignored):

- `relu_approximation.png` — 2×3 grid of fits with 1 → 100 ReLU units.
- `relu_bends.png` — how each extra ReLU term adds exactly one bend.

Plus a console table showing the approximation error collapsing as units are
added — which is also why a network with only a handful of ReLU units often
underfits badly.
