"""Cat: robust optimization using convergence agreement throttling."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Iterable
from typing import Any

import torch
from torch.optim.optimizer import Optimizer

__all__ = ["Cat"]

Params = Iterable[torch.Tensor] | Iterable[dict]
DType = torch.dtype | str | None


class Cat(Optimizer):
    r"""Implements the Cat optimizer (Convergence Agreement Throttling).

    Cat is a sign-momentum optimizer in the Lion family. Like Lion, it steps in
    the direction of the sign of an interpolation between momentum and the
    current gradient. Unlike Lion, every element's step is scaled by an EMA of
    how often that element's gradient sign *agrees* with its momentum sign.
    Because the scale differs per element, it changes the direction of the
    update vector, not just its length: elements whose gradient keeps
    contradicting their momentum (an unstable direction, e.g. across a narrow
    valley) take relatively smaller steps, so the trajectory is steered
    towards regions where the gradient field is stable.

    .. math::
        \begin{aligned}
            &\textbf{input}: \eta \text{ (lr)}, \beta_1, \beta_2 \text{ (betas)},
                \lambda \text{ (weight decay)}, \sigma \text{ (noise level)},
                q \text{ (winsorize)}, a_0 \text{ (init agreement)} \\
            &\textbf{initialize}: m_0 \leftarrow 0, \; a_0 \leftarrow a_0 \\
            &\textbf{for } t = 1, 2, \ldots \textbf{ do} \\
            &\quad g_t \leftarrow \nabla_\theta f_t(\theta_{t-1}) \\
            &\quad g_t \leftarrow \mathrm{clip}(g_t, -c_t, c_t), \quad
                c_t = \text{the } (1-q) \text{ quantile of } |g_t|
                \text{ over the tensor} \\
            &\quad u_t \leftarrow \mathrm{sign}\big(\beta_1 m_{t-1} + (1-\beta_1) g_t\big) \\
            &\quad c^{agree}_t \leftarrow \tfrac{1}{2}\big(1 + \mathrm{sign}(m_{t-1})\,
                \mathrm{sign}(g_t)\big) \in \{0, \tfrac12, 1\} \\
            &\quad s_t \leftarrow \big(\beta_1 a_{t-1} + (1-\beta_1) c^{agree}_t\big)^2 \\
            &\quad \theta_t \leftarrow \theta_{t-1} - \eta\, s_t \odot
                \big(u_t + \sigma \xi_t + \lambda\, \mathrm{sign}(\theta_{t-1})\big),
                \quad \xi_t \sim \mathcal{N}(0, I) \\
            &\quad a_t \leftarrow \beta_2 a_{t-1} + (1-\beta_2) c^{agree}_t \\
            &\quad m_t \leftarrow \beta_2 m_{t-1} + (1-\beta_2) g_t \\
            &\textbf{return } \theta_t
        \end{aligned}

    All operations are element-wise except the clipping quantile, which is
    computed per parameter tensor.

    **Agreement.** :math:`c^{agree}` is 1 where the gradient and momentum signs
    agree, 0 where they disagree, and 1/2 ("unknown") where either is exactly
    zero (e.g. on the first step, where the momentum is zero, or for elements
    with an exactly zero gradient). The agreement EMA :math:`a` uses
    :math:`\beta_2`, like the momentum; the scale :math:`s` uses the same
    :math:`\beta_1` interpolation as the direction, with this step's agreement.
    In practice the agreement of most elements sits near 0.5, so :math:`s` is
    a fraction of 1 and the typical step is a fraction of ``lr``.

    **Weight decay** is not L1 regularization (which would add
    :math:`\lambda\,\mathrm{sign}(\theta)` to the gradient and pass through the
    momentum, agreement and sign) and not AdamW/Lion decay (which is
    proportional to :math:`\theta`). :math:`\lambda\,\mathrm{sign}(\theta)` is
    added to the sign step, after the sign and before the agreement scale, so
    it never enters :math:`m` or :math:`a`. A step towards zero has size
    :math:`\eta s (1 + \lambda)`, a step away from zero
    :math:`\eta s (1 - \lambda)`: the random-walk jitter is skewed towards zero,
    independently of :math:`|\theta|`. With :math:`\lambda \ge 1` an element can
    no longer move away from zero.

    **Noise** :math:`\sigma \xi_t` is added to the sign step and scaled by
    :math:`s_t` like the rest. It keeps exploration going where the agreement is
    low.

    **Winsorization** (optional, off by default) clips the largest ``winsorize`` fraction of :math:`|g|` in
    each tensor to the quantile. The direction is a sign, so clipping acts
    through the momentum, keeping a few outlier gradients from dominating it.
    The quantile is estimated on a deterministic, layout-independent
    subsample of ``winsorize_samples`` elements (positions
    ``(offset + i * s) mod n`` with ``s`` coprime to ``n``; the offset moves
    every step), which costs O(``winsorize_samples``) instead of a selection
    over the whole tensor and does not consume random numbers. On real
    gradients of convolutional and transformer layers the realized clipped
    fraction stayed within 0.5 percentage points of ``winsorize`` with 16384
    samples.
    Set ``winsorize_samples=None`` for the exact per-tensor quantile.

    Args:
        params (iterable): Iterable of parameters to optimize or dicts defining
            parameter groups. Every hyperparameter below except
            ``state_dtype`` can be set per group.
        lr (float, optional): Learning rate :math:`\eta`. The largest possible
            per-element step is ``lr * (1 + weight_decay + |noise|)``; typical
            steps are smaller because the agreement scale is usually below 1.
            Default: ``5e-4``.
        betas (Tuple[float, float], optional): ``(beta1, beta2)``. ``beta1``
            interpolates the current gradient into the update direction and the
            agreement scale; ``beta2`` is the decay rate of the stored momentum
            and agreement EMAs. Default: ``(0.95, 0.99)``.
        weight_decay (float, optional): :math:`\lambda`, the skew of the step
            towards zero (see above). ``0`` disables it. Default: ``0.05``.
        init_agreement (float, optional): Initial value of the agreement EMA,
            in ``[0, 1]``. Smaller values make the first steps smaller; at
            ``0.5`` (neutral) the first scale is 0.25 everywhere.
            Default: ``0.5``.
        winsorize (float, optional): Fraction ``q`` in ``[0, 1)`` of the
            largest-magnitude gradient entries of each tensor that are clipped
            to the ``(1 - q)`` quantile, i.e. at most ``floor(q * n)`` elements
            of an ``n``-element tensor, so tensors with fewer than ``1 / q``
            elements are not clipped. ``0`` disables clipping. Default: ``0`` (off).
            In our benchmarks clipping did not help and made training at high
            learning rates less stable; e.g. ``0.05`` is an option to try for
            gradients with heavy outliers.
        winsorize_samples (int or None, optional): Maximum number of elements
            used to estimate the clipping quantile (see "Winsorization"). Tensors with at most this
            many elements use the exact quantile. ``None`` always uses the exact
            quantile (slower, about half of the step time on large models).
            Default: ``16384``.
        noise_level (float, optional): Standard deviation :math:`\sigma` of the
            Gaussian noise added to the sign step. ``0`` disables it. The noise
            is drawn from the global PyTorch RNG of the parameter's device.
            Default: ``0.2``.
        state_dtype (torch.dtype, str or None, optional): Minimum dtype of the
            momentum and agreement buffers (and of the update computation); the
            buffers use the wider of this and the parameter's dtype, so float64
            parameters keep float64 state. The default ``torch.float32`` keeps
            the state accurate for bfloat16/float16 parameters: a bfloat16
            agreement EMA stalls near 0.98 because its increments fall below
            bfloat16 resolution. Parameters are updated in their own dtype.
            ``None`` uses the parameter's dtype. Strings such as ``"float32"``
            are accepted. Default: ``torch.float32``.
        report_hist (bool, optional): If ``True``, after every step store a
            histogram of the agreement values of each group in
            ``group["agreement_hist"]`` (a float tensor of ``num_bins`` counts
            over ``[0, 1]``, on the device of the group's parameters). For
            diagnostics: a healthy run has a narrow distribution around 0.5;
            one drifting far from 0.5 is a warning sign. Costs one ``histc``
            per tensor. Default: ``False``.
        num_bins (int, optional): Number of histogram bins for
            ``report_hist``. Default: ``64``.

    State:
        For every parameter ``p`` with a gradient, ``optimizer.state[p]``
        holds ``"step"`` (int, number of updates), ``"momentum"`` and
        ``"agreement"`` (tensors shaped like ``p``, dtype ``state_dtype``).
        Memory: two extra buffers per parameter, like Adam.

    Example:
        >>> optimizer = Cat(model.parameters(), lr=5e-4)
        >>> optimizer.zero_grad()
        >>> loss_fn(model(input), target).backward()
        >>> optimizer.step()

    .. note::
        Sparse and complex gradients are not supported. Parameters whose
        ``.grad`` is ``None`` are skipped and their state is not created.
    """

    def __init__(
        self,
        params: Params,
        lr: float = 5e-4,
        betas: tuple[float, float] = (0.95, 0.99),
        weight_decay: float = 0.05,
        init_agreement: float = 0.5,
        winsorize: float = 0.0,
        winsorize_samples: int | None = 16384,
        noise_level: float = 0.2,
        state_dtype: DType = torch.float32,
        report_hist: bool = False,
        num_bins: int = 64,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if len(betas) != 2 or not all(0.0 <= b <= 1.0 for b in betas):
            raise ValueError(f"Invalid betas: {betas}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")
        if not 0.0 <= init_agreement <= 1.0:
            raise ValueError(f"Invalid init_agreement: {init_agreement}")
        if not 0.0 <= winsorize < 1.0:
            raise ValueError(f"Invalid winsorize: {winsorize}")
        if winsorize_samples is not None and winsorize_samples < 1:
            raise ValueError(f"Invalid winsorize_samples: {winsorize_samples}")
        if noise_level < 0.0:
            raise ValueError(f"Invalid noise_level: {noise_level}")
        if num_bins < 1:
            raise ValueError(f"Invalid num_bins: {num_bins}")

        defaults = {
            "lr": lr,
            "betas": tuple(betas),
            "weight_decay": weight_decay,
            "init_agreement": init_agreement,
            "winsorize": winsorize,
            "winsorize_samples": winsorize_samples,
            "noise_level": noise_level,
            "report_hist": report_hist,
            "num_bins": num_bins,
        }
        super().__init__(params, defaults)
        self.state_dtype = _parse_dtype(state_dtype)

    def _state_dtype_for(self, p: torch.Tensor) -> torch.dtype:
        if self.state_dtype is None:
            return p.dtype
        return torch.promote_types(self.state_dtype, p.dtype)

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load optimizer state, keeping the state at ``state_dtype`` precision.

        ``torch.optim.Optimizer.load_state_dict`` casts floating-point state to
        each parameter's dtype, which would turn fp32 state of bf16/fp16
        parameters into low precision. The saved buffers are restored at
        ``promote_types(state_dtype, param.dtype)`` instead.
        """
        saved = state_dict["state"]
        ids = [i for g in state_dict["param_groups"] for i in g["params"]]
        params = [p for g in self.param_groups for p in g["params"]]
        super().load_state_dict(state_dict)
        for pid, p in zip(ids, params):
            if pid not in saved or p not in self.state:
                continue
            for key in ("momentum", "agreement"):
                value = saved[pid].get(key)
                if torch.is_tensor(value):
                    self.state[p][key] = value.to(
                        device=p.device, dtype=self._state_dtype_for(p)
                    ).clone(memory_format=torch.preserve_format)

    @torch.no_grad()
    def step(self, closure: Callable[[], torch.Tensor] | None = None):
        """Perform a single optimization step.

        Args:
            closure (Callable, optional): A closure that re-evaluates the model
                and returns the loss. It is called with gradients enabled.

        Returns:
            The loss returned by ``closure``, or ``None`` if no closure was
            given.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            beta1, beta2 = group["betas"]
            winsorize = group["winsorize"]
            samples = group["winsorize_samples"]
            noise_level = group["noise_level"]
            agreement_hist = None

            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("Cat does not support sparse gradients")
                if torch.is_complex(p):
                    raise RuntimeError("Cat does not support complex parameters")

                state = self.state[p]
                dtype = self._state_dtype_for(p)
                if len(state) == 0:
                    state["step"] = 0
                    state["momentum"] = torch.zeros_like(
                        p, dtype=dtype, memory_format=torch.preserve_format
                    )
                    state["agreement"] = torch.full_like(
                        p, group["init_agreement"], dtype=dtype,
                        memory_format=torch.preserve_format,
                    )
                momentum: torch.Tensor = state["momentum"]
                agreement: torch.Tensor = state["agreement"]
                step = state["step"]
                state["step"] = step + 1

                grad = p.grad.to(dtype)
                if winsorize > 0.0:
                    grad = _winsorize(grad, winsorize, samples, step)

                # Lion-style direction: sign of the beta1 blend of momentum and gradient.
                update = momentum.mul(beta1).add_(grad, alpha=1.0 - beta1).sign_()
                if noise_level > 0.0:
                    update.add_(torch.randn_like(update), alpha=noise_level)
                if wd != 0.0:
                    update.add_(p.sign().to(dtype), alpha=wd)
                # Agreement: 1 = signs agree, 0 = disagree, 0.5 = unknown (a zero).
                agreement_t = torch.sign(momentum).mul_(torch.sign(grad)).add_(1.0).mul_(0.5)
                scale = agreement.mul(beta1).add_(agreement_t, alpha=1.0 - beta1).square_()
                p.add_(update.mul_(scale).to(p.dtype), alpha=-lr)

                agreement.mul_(beta2).add_(agreement_t, alpha=1.0 - beta2)
                momentum.mul_(beta2).add_(grad, alpha=1.0 - beta2)

                if group["report_hist"]:
                    hist = torch.histc(
                        agreement.flatten().float(), bins=group["num_bins"], min=0.0, max=1.0
                    )
                    agreement_hist = hist if agreement_hist is None else agreement_hist + hist

            if agreement_hist is not None:
                group["agreement_hist"] = agreement_hist

        return loss


def _parse_dtype(dtype: DType) -> torch.dtype | None:
    if dtype is None or isinstance(dtype, torch.dtype):
        return dtype
    if isinstance(dtype, str):
        value = getattr(torch, dtype.removeprefix("torch."), None)
        if isinstance(value, torch.dtype):
            return value
    raise ValueError(f"Invalid state_dtype: {dtype!r}")


@functools.lru_cache(maxsize=4096)
def _coprime_step(n: int) -> int:
    """An index step near ``n / golden ratio`` that is coprime with ``n``.

    ``(i * step) mod n`` for ``i = 0, 1, ...`` then visits distinct positions
    spread evenly over the whole tensor, without aligning to its layout (a plain
    stride such as 36 on a 3x3 conv kernel would see one kernel position only).
    """
    step = int(n * 0.6180339887498949) | 1
    while math.gcd(step, n) != 1:
        step += 2
    return step


def _winsorize(
    grad: torch.Tensor, fraction: float, samples: int | None, step: int
) -> torch.Tensor:
    """Clip ``|grad|`` at its ``(1 - fraction)`` quantile, per tensor.

    With ``samples`` set and a tensor larger than ``samples``, the quantile is
    estimated on ``samples`` elements at positions ``(offset + i * s) mod n``,
    with ``s`` coprime to ``n`` and an offset that moves every step: a
    deterministic, layout-independent subsample (no random numbers used).
    """
    flat = grad.flatten()
    n = flat.numel()
    if samples is not None and n > samples:
        offset = (step * 7919) % n
        idx = torch.arange(samples, device=flat.device).mul_(_coprime_step(n)).add_(offset)
        flat = flat[idx.remainder_(n)]
        n = samples
    # ceil: clip at most a `fraction` of the elements (floor would always clip
    # the largest element of small tensors, e.g. half of a 2-element tensor).
    k = max(1, math.ceil((1.0 - fraction) * n))
    if k >= n:
        return grad
    clip_value = torch.kthvalue(flat.abs(), k).values
    return grad.clamp(-clip_value, clip_value)
