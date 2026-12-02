"""Cat: robust optimization using convergence agreement throttling."""

from __future__ import annotations

from typing import Callable, Iterable, Optional, Tuple, Union

import torch
from torch.optim.optimizer import Optimizer

Params = Union[Iterable[torch.Tensor], Iterable[dict]]


class Cat(Optimizer):
    r"""Cat optimizer (Convergence Agreement Throttling).

    Cat is a sign-momentum optimizer in the Lion family. Like Lion, it takes the
    sign of an interpolation of momentum and gradient as the base step. Unlike
    Lion, each element's step is scaled by an EMA of how often its gradient sign
    agrees with its momentum sign. Because the scale differs per element, it
    changes the *direction* of the update, steering optimization towards regions
    where the gradient field is stable.

    For every parameter :math:`\theta` with gradient :math:`g`, momentum
    :math:`m` and agreement :math:`a` (per-element EMAs), one step is::

        g     = winsorize(g, q)                        # clip |g| at its (1-q) quantile
        u     = sign(beta1 * m + (1 - beta1) * g)      # Lion-style direction
        c     = [signbit(m) == signbit(g)]             # current agreement (0/1)
        s     = (beta1 * a + (1 - beta1) * c) ** 2     # agreement scale in [0, 1]
        theta -= lr * s * (u + sigma * N(0, 1) + wd * sign(theta))
        a     = beta2 * a + (1 - beta2) * c
        m     = beta2 * m + (1 - beta2) * g

    Args:
        params: Iterable of parameters or dicts defining parameter groups.
        lr: Learning rate. No element moves by more than
            ``lr * (1 + wd + |noise|)`` per step; in practice the agreement of
            most elements sits near 0.5, so typical steps are a fraction of lr.
        betas: ``(beta1, beta2)``. ``beta1`` interpolates the current gradient
            into the update direction and the agreement scale; ``beta2`` is the
            decay rate of the stored momentum and agreement EMAs.
        weight_decay: ``wd``, a constant skew of the step towards zero:
            ``wd * sign(theta)`` is added to the sign step, after the sign and
            before the agreement scale, so it never enters ``m`` or ``a``.
            Steps towards zero have size ``lr * s * (1 + wd)``, steps away from
            zero ``lr * s * (1 - wd)``; with ``wd >= 1`` an element can no
            longer move away from zero. This is neither L1 regularization (a
            gradient term) nor AdamW/Lion decay (proportional to ``theta``).
        init_agreement: Initial value of the agreement EMA in ``[0, 1]``.
            Smaller values make the first steps smaller. Zero momentum counts
            as positive, so on the first step positive gradients count as
            agreeing and negative ones do not.
        winsorize: Fraction ``q`` in ``[0, 1)`` of largest-magnitude gradient
            entries (per tensor) that are clipped to the ``(1 - q)`` quantile.
            The direction is a sign, so this matters through the momentum.
            ``0`` disables clipping.
        noise_level: Standard deviation ``sigma`` of the Gaussian noise added to
            the sign step (scaled by ``s`` like the rest). ``0`` disables it.
        report_hist: If ``True``, store a histogram of agreement values for
            each parameter group in ``group["agreement_hist"]`` after every
            step (diagnostics only; costs one ``histc`` per tensor).
        num_bins: Number of histogram bins when ``report_hist`` is enabled.
    """

    def __init__(
        self,
        params: Params,
        lr: float = 5e-4,
        betas: Tuple[float, float] = (0.9, 0.97),
        weight_decay: float = 0.05,
        init_agreement: float = 0.5,
        winsorize: float = 0.05,
        noise_level: float = 0.2,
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
        if noise_level < 0.0:
            raise ValueError(f"Invalid noise_level: {noise_level}")
        if num_bins < 1:
            raise ValueError(f"Invalid num_bins: {num_bins}")

        defaults = dict(
            lr=lr,
            betas=tuple(betas),
            weight_decay=weight_decay,
            init_agreement=init_agreement,
            winsorize=winsorize,
            noise_level=noise_level,
            report_hist=report_hist,
            num_bins=num_bins,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], float]] = None):
        """Perform a single optimization step.

        Args:
            closure: Optional callable that re-evaluates the model and
                returns the loss.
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
            noise_level = group["noise_level"]
            agreement_hist = None

            for p in group["params"]:
                grad = p.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise RuntimeError("Cat does not support sparse gradients")

                state = self.state[p]
                if len(state) == 0:
                    state["momentum"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state["agreement"] = torch.full_like(
                        p, group["init_agreement"], memory_format=torch.preserve_format
                    )
                momentum: torch.Tensor = state["momentum"]
                agreement: torch.Tensor = state["agreement"]

                if winsorize > 0.0:
                    grad = _winsorize(grad, winsorize)

                # Sign-momentum direction (beta1 blends in the fresh gradient).
                update = momentum.mul(beta1).add_(grad, alpha=1.0 - beta1).sign_()
                noise = torch.randn_like(update) * noise_level if noise_level > 0 else 0.0
                # 1 where the gradient sign agrees with the momentum sign, else 0.
                agreement_t = ~(torch.signbit(momentum) ^ torch.signbit(grad))
                scale = agreement.mul(beta1).add_(agreement_t, alpha=1.0 - beta1).square_()

                if wd != 0.0:
                    p.add_(p.sign().mul_(scale), alpha=-lr * wd)
                p.add_(update.add_(noise).mul_(scale), alpha=-lr)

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


def _winsorize(grad: torch.Tensor, fraction: float) -> torch.Tensor:
    """Clip ``|grad|`` at its ``(1 - fraction)`` quantile (per tensor)."""
    k = max(1, int((1.0 - fraction) * grad.numel()))
    clip_value = torch.kthvalue(grad.abs().flatten(), k).values
    return grad.clamp(-clip_value, clip_value)
