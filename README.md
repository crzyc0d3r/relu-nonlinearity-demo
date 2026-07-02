# relu-nonlinearity-demo

ReLU looks suspiciously linear — two straight segments joined at zero — yet
it is *the* non-linear activation of modern deep learning. This tiny demo
makes the reason visual and concrete.

The key observation: a neuron computes `ReLU(w · x + b)`, which is just a
ReLU **shifted** by the bias and **scaled** by the weights. The network's
output is therefore a weighted sum of many differently shifted ReLUs. Each
added term contributes one more *bend* to an otherwise piecewise-linear
function, and with enough terms the bends become indistinguishable from a
smooth curve. ReLU never adds "true" curvature — it is the army of shifted
ReLUs acting together that creates the perception of one.

The script fits `y = x²` with sums of `w_i · ReLU(x − b_i)` for 1, 2, 3, 5,
20, and 100 units (weights via ordinary least squares, so no training loop or
hyperparameters), and prints the MSE at each size. At 1 unit the fit is a
kinked line; at 100 units it is visually indistinguishable from the parabola.

## Code map

| File | Responsibility |
| --- | --- |
| `demo.py` | Everything: ReLU basis construction, least-squares fit, both plots, and the MSE-vs-units table. |
| `requirements.txt` | numpy + matplotlib. |

(Single-file demo — no architecture diagram needed.)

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
