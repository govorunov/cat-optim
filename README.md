# Cat

**Cat** (Convergence Agreement Throttling) is a robust PyTorch optimizer.

Cat is a sign-momentum optimizer in the Lion family. Like Lion, it steps along
the sign of an interpolation between momentum and the current gradient. Unlike
Lion, every element's step is scaled by an EMA of how often its gradient sign
*agrees* with its momentum sign. Because the scale differs per element, it
changes the direction of the update, not only its length: elements whose
gradient keeps contradicting their momentum take relatively smaller steps, which
steers optimization towards regions where the gradient field is stable.
A small Gaussian noise is added to the step; gradients can optionally be
winsorized per tensor.

> Paper: *Robust optimization using convergence agreement throttling* (in preparation).

- [Installation](#installation)
- [Quick start](#quick-start)
- [Algorithm](#algorithm)
- [Hyperparameters](#hyperparameters)
- [Choosing hyperparameters](#choosing-hyperparameters)
- [State, checkpoints and diagnostics](#state-checkpoints-and-diagnostics)
- [Performance](#performance)
- [Limitations](#limitations)

## Installation

```bash
pip install git+https://github.com/govorunov/cat-optim.git
pip install -e ".[dev]"   # from a clone: development install with pytest and ruff
```

Requires Python >= 3.10 and PyTorch >= 2.0. The package is `cat-optim`; the
import name is `cat_optim`.

## Quick start

```python
import torch
from cat_optim import Cat

model = torch.nn.Linear(10, 1)
optimizer = Cat(model.parameters(), lr=5e-4)

for data, target in dataloader:
    optimizer.zero_grad()
    loss = torch.nn.functional.mse_loss(model(data), target)
    loss.backward()
    optimizer.step()
```

Per-parameter-group settings work as in any PyTorch optimizer:

```python
optimizer = Cat([
    {"params": model.backbone.parameters()},
    {"params": model.head.parameters(), "lr": 1e-4, "weight_decay": 0.0},
], lr=5e-4)
```

Learning-rate schedulers from `torch.optim.lr_scheduler` work unchanged.

## Algorithm

State per element: momentum `m` (starts at 0) and agreement `a` in `[0, 1]`
(starts at `init_agreement`). For each step, with gradient `g` and parameter
`theta`:

```
g      = clip(g, -c, c)            c = (1 - winsorize) quantile of |g| (only if winsorize > 0)
u      = sign(beta1 * m + (1 - beta1) * g)                    # Lion's direction
agree  = (1 + sign(m) * sign(g)) / 2                          # 1 agree, 0 disagree, 0.5 unknown
s      = (beta1 * a + (1 - beta1) * agree) ** 2               # agreement scale in [0, 1]
theta -= lr * s * (u + noise_level * N(0, 1) + weight_decay * sign(theta))
a      = beta2 * a + (1 - beta2) * agree
m      = beta2 * m + (1 - beta2) * g
```

Notes:

- **Direction.** As in Lion, `beta1` interpolates momentum and the current
  gradient for the update; `beta2` is the slower EMA kept as momentum.
- **Agreement.** Where the momentum or the gradient is exactly zero (the first
  step, or elements that never get a gradient), agreement is "unknown" (0.5).
  The agreement EMA uses `beta2`; the scale uses the same `beta1` interpolation
  as the direction, with this step's agreement.
- **The scale multiplies everything:** direction, noise and weight decay. In
  practice most elements' agreement sits near 0.5, so `s` is a fraction of 1
  everywhere and `lr` is not the step size you observe.
- **Weight decay is a skew, not a penalty.** `weight_decay * sign(theta)` is
  added to the step after the sign, so it never enters `m` or `a`. A step
  towards zero is `lr * s * (1 + wd)` long, a step away from zero
  `lr * s * (1 - wd)`, independently of `|theta|`. This is neither L1
  regularization (a gradient term) nor AdamW/Lion decay (proportional to
  `theta`). With `wd >= 1` an element can no longer move away from zero.
- **Winsorization** (optional, off by default) clips the largest `winsorize` fraction of `|g|` per tensor.
  The direction is a sign, so this matters through the momentum, where it
  keeps a few outlier gradients from dominating `m`.

## Hyperparameters

| Argument | Default | Description |
|---|---|---|
| `params` | | Iterable of parameters or dicts defining parameter groups. |
| `lr` | `5e-4` | Learning rate. Largest possible per-element step: `lr * (1 + weight_decay + \|noise\|)`; typical steps are smaller. |
| `betas` | `(0.95, 0.99)` | `beta1`: interpolation of the current gradient into the direction and the scale. `beta2`: decay of the momentum and agreement EMAs. |
| `weight_decay` | `0.05` | Skew of every step towards zero (see above). `0` disables it. |
| `init_agreement` | `0.5` | Initial agreement in `[0, 1]`. Smaller values make the first steps smaller; at 0.5 the first scale is 0.25. |
| `winsorize` | `0` | Off by default: in our benchmarks it did not help and made training at high learning rates less stable. Fraction of the largest `\|g\|` per tensor clipped to the quantile. Clips at most `floor(winsorize * n)` of `n` elements, so tensors with fewer than `1 / winsorize` elements are untouched. `0` disables it. |
| `winsorize_samples` | `16384` | Maximum number of elements used to estimate the clipping quantile (deterministic, layout-independent subsample: positions `(offset + i*s) mod n` with `s` coprime to `n`, offset moving each step; no RNG use). Smaller tensors use the exact quantile. `None` = always exact. |
| `noise_level` | `0.2` | Std of the Gaussian noise added to the sign step (scaled by `s` like the rest). `0` disables it. Uses the global PyTorch RNG. |
| `state_dtype` | `torch.float32` | Minimum dtype of the momentum/agreement buffers and of the update math (the wider of this and the parameter dtype is used, so bf16 params get fp32 state and fp64 params keep fp64). `None` = parameter dtype. Strings like `"float32"` work. |
| `report_hist` | `False` | Store a histogram of agreement values per group in `group["agreement_hist"]` after each step. |
| `num_bins` | `64` | Number of histogram bins for `report_hist`. |

All arguments except `state_dtype` can be set per parameter group.

`step(closure=None)` performs one update and returns the loss computed by
`closure` (called with gradients enabled), or `None` without a closure.

## Choosing hyperparameters

- **Learning rate.** The values below are the ones used in our benchmark
  configs, not tuned optima: `5e-4` for CNNs, MLPs, VAEs and RNNs, `3e-4` for
  a small ViT, and `5e-3`-`1e-2` for logistic regression and 2D test functions.
  On a larger model, `1e-3` diverged after ~3k steps where `1e-4` trained
  stably. If training diverges late, lower the lr: Cat slows parameter drift but
  does not bound the parameter norm.
- **Schedule.** Our benchmarks use a 1-epoch linear warmup followed by cosine
  decay to 0, the same as for AdamW. Lower `init_agreement` if the first steps
  are still too aggressive.
- **Deterministic runs:** set `noise_level=0`. **No decay:** set
  `weight_decay=0` to disable the skew towards zero.
- **Watch the agreement histogram.** Expect a narrow distribution around 0.5.
  What matters is how far and how widely it is skewed away from 0.5; a
  distribution drifting far from 0.5 is a warning sign, not progress.

## State, checkpoints and diagnostics

- `optimizer.state[p]` holds `"step"` (int), `"momentum"` and `"agreement"`
  (tensors shaped like `p`). Memory: two buffers per parameter, the same as
  Adam and one more than Lion.
- `optimizer.state_dict()` / `load_state_dict()` work as usual and restore the
  winsorization subsample offset. Unlike the base `torch.optim.Optimizer`,
  loading keeps the state at `state_dtype` precision (fp32 by default) for
  bf16/fp16 parameters instead of casting it to the parameter dtype. The noise uses PyTorch's global RNG; save and
  restore `torch.get_rng_state()` (and the CUDA RNG) for bit-exact resumes.
- With `report_hist=True`, read `optimizer.param_groups[i]["agreement_hist"]`
  after `step()` and log it, e.g. as a wandb histogram.

## Performance

Cat's cost is a handful of element-wise kernels per tensor, similar to Lion.
Measured on a GPT-like model (25M parameters, 73 tensors, Apple M-series GPU):
55 ms/step with the defaults (no winsorization). Optional winsorization adds the
clipping quantile: 64 ms/step with `winsorize=0.05` and the sampled quantile,
112 ms/step with `winsorize_samples=None`. On real gradients of conv and
transformer layers (TorchOBS `cifar100_wrn404`, `ptb_gpt_micro`,
`food101_vit_micro`, ...), the realized clipped fraction with 16384 samples
stayed within 0.5 percentage points of `winsorize`.

## Limitations

- Sparse and complex gradients are not supported.
- Under FSDP/ZeRO sharding, clipping quantiles are computed per local shard.
- Parameters whose `.grad` is `None` are skipped.

## Development

```bash
pip install -e ".[dev]"
pytest
```

## License

MIT. See [LICENSE](LICENSE).
