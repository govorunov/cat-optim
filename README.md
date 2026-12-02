# Cat

**Cat** (Convergence Agreement Throttling) is a robust PyTorch optimizer.

Cat is a sign-momentum optimizer in the Lion family. Like Lion, it takes the
sign of an interpolation of momentum and gradient as the base step. Unlike Lion,
each element's step is scaled by an EMA of how often its gradient sign agrees
with its momentum sign. Because the scale differs per element, it changes the
*direction* of the update, steering optimization towards regions where the
gradient field is stable. Gradients are winsorized per tensor and a small
Gaussian noise is added to the step.

> Paper: *Robust optimization using convergence agreement throttling* (in preparation).

## Installation

```bash
pip install git+https://github.com/govorunov/cat-optim.git
pip install .            # from a clone of this repository
pip install -e ".[dev]"  # development install with pytest and ruff
```

Requires Python >= 3.10 and PyTorch >= 2.0.

## Usage

```python
import torch
from cat_optim import Cat

model = torch.nn.Linear(10, 1)
optimizer = Cat(model.parameters(), lr=1e-3)

for data, target in dataloader:
    optimizer.zero_grad()
    loss = torch.nn.functional.mse_loss(model(data), target)
    loss.backward()
    optimizer.step()
```

## Algorithm

For each parameter tensor `theta` with gradient `g`, momentum `m` and agreement
`a` (per-coordinate EMAs):

```
g     = winsorize(g, q)                        # clip |g| at its (1-q) quantile
u     = sign(beta1 * m + (1 - beta1) * g)      # sign-momentum direction
c     = [signbit(m) == signbit(g)]             # current agreement (0 or 1)
s     = (beta1 * a + (1 - beta1) * c) ** 2     # throttling scale in [0, 1]
theta -= lr * s * (u + sigma * N(0, 1) + wd * sign(theta))
a     = beta2 * a + (1 - beta2) * c
m     = beta2 * m + (1 - beta2) * g
```

## Parameters

| Parameter | Default | Description |
|---|---|---|
| `lr` | `5e-4` | Learning rate. Typical steps are a fraction of it, since most agreement values sit near 0.5. |
| `betas` | `(0.9, 0.97)` | `beta1` blends the current gradient into the update direction and scale; `beta2` is the decay of the stored momentum and agreement EMAs. |
| `weight_decay` | `0.05` | Constant skew of the step towards zero (`wd * sign(theta)` added to the sign step): steps towards zero are `(1 + wd)` long, steps away `(1 - wd)`. Not L1 regularization and not AdamW/Lion decay. |
| `init_agreement` | `0.5` | Initial agreement in `[0, 1]`; smaller values make the first steps smaller. Zero momentum counts as positive (`signbit`), so on the first step only positive gradients count as agreeing. |
| `winsorize` | `0.05` | Fraction of largest-magnitude gradient entries per tensor clipped to the `(1 - q)` quantile. `0` disables. |
| `noise_level` | `0.2` | Std of Gaussian noise added to the sign step (scaled by the agreement like the rest). `0` disables. |
| `report_hist` | `False` | Store a histogram of agreement values per group in `group["agreement_hist"]` (diagnostics). |
| `num_bins` | `64` | Number of histogram bins. |

All hyperparameters can be set per parameter group.

## Development

```bash
pip install -e ".[dev]"
pytest
```

## License

MIT. See [LICENSE](LICENSE).
