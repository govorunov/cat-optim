import copy

import pytest
import torch

from cat_optim import Cat


def _quadratic_problem(seed=0, dim=20):
    g = torch.Generator().manual_seed(seed)
    target = torch.randn(dim, generator=g)
    x = torch.nn.Parameter(torch.zeros(dim))
    return x, target


def _train(opt_kwargs, steps=300, seed=0):
    torch.manual_seed(seed)
    x, target = _quadratic_problem(seed)
    opt = Cat([x], **opt_kwargs)
    for _ in range(steps):
        opt.zero_grad()
        loss = ((x - target) ** 2).sum()
        loss.backward()
        opt.step()
    return x.detach(), target, opt


def test_converges_on_quadratic():
    x, target, _ = _train({"lr": 0.05, "noise_level": 0.0})
    assert ((x - target) ** 2).sum() < 0.05 * (target**2).sum()


def test_step_size_is_bounded_by_lr():
    torch.manual_seed(0)
    p = torch.nn.Parameter(torch.randn(1000))
    opt = Cat([p], lr=0.1, noise_level=0.0, init_agreement=1.0, weight_decay=0.0)
    before = p.detach().clone()
    p.grad = torch.randn(1000) * 100
    opt.step()
    assert (p.detach() - before).abs().max() <= 0.1 + 1e-6


def test_zero_init_agreement_throttles_first_step():
    p = torch.nn.Parameter(torch.ones(10))
    opt = Cat([p], lr=0.1, init_agreement=0.0, noise_level=0.0, betas=(1.0, 0.97))
    p.grad = torch.ones(10)
    opt.step()
    assert torch.equal(p.detach(), torch.ones(10))


def test_deterministic_given_seed():
    a, _, _ = _train({"lr": 0.01, "noise_level": 0.3, "weight_decay": 0.01}, steps=50, seed=1)
    b, _, _ = _train({"lr": 0.01, "noise_level": 0.3, "weight_decay": 0.01}, steps=50, seed=1)
    assert torch.equal(a, b)


def test_state_dict_roundtrip():
    torch.manual_seed(0)
    model = torch.nn.Linear(5, 3)
    opt = Cat(model.parameters(), lr=0.01, noise_level=0.0)
    for _ in range(3):
        opt.zero_grad()
        model(torch.randn(4, 5)).sum().backward()
        opt.step()
    model2 = copy.deepcopy(model)
    opt2 = Cat(model2.parameters(), lr=0.01, noise_level=0.0)
    opt2.load_state_dict(copy.deepcopy(opt.state_dict()))
    x = torch.randn(4, 5)
    for m, o in ((model, opt), (model2, opt2)):
        o.zero_grad()
        m(x).sum().backward()
        o.step()
    for p1, p2 in zip(model.parameters(), model2.parameters()):
        assert torch.equal(p1, p2)


def test_closure_returns_loss():
    p = torch.nn.Parameter(torch.ones(3))
    opt = Cat([p])

    def closure():
        opt.zero_grad()
        loss = (p**2).sum()
        loss.backward()
        return loss

    assert opt.step(closure).item() == pytest.approx(3.0)


def test_params_without_grad_are_skipped():
    a = torch.nn.Parameter(torch.ones(3))
    b = torch.nn.Parameter(torch.ones(3))
    opt = Cat([a, b], lr=0.1, init_agreement=1.0, noise_level=0.0)
    a.grad = torch.ones(3)
    opt.step()
    assert torch.equal(b.detach(), torch.ones(3))
    assert len(opt.state[b]) == 0


def test_agreement_histogram():
    p = torch.nn.Parameter(torch.randn(100))
    opt = Cat([p], report_hist=True, num_bins=32)
    p.grad = torch.randn(100)
    opt.step()
    hist = opt.param_groups[0]["agreement_hist"]
    assert hist.shape == (32,) and hist.sum().item() == 100


def test_per_group_hyperparameters():
    a = torch.nn.Parameter(torch.ones(4))
    b = torch.nn.Parameter(torch.ones(4))
    opt = Cat([{"params": [a]}, {"params": [b], "init_agreement": 1.0}],
              lr=0.1, init_agreement=0.0, noise_level=0.0, weight_decay=0.0,
              betas=(0.9, 0.97))
    a.grad = torch.ones(4)
    b.grad = torch.ones(4)
    opt.step()
    # Fresh momentum is 0, so this step's agreement is 0.5 (unknown) everywhere:
    # a moves by lr * (0.9 * 0 + 0.1 * 0.5) ** 2, b by lr * (0.9 * 1 + 0.1 * 0.5) ** 2.
    assert torch.allclose(a.detach(), torch.full((4,), 1 - 0.1 * 0.05**2))
    assert torch.allclose(b.detach(), torch.full((4,), 1 - 0.1 * 0.95**2))


@pytest.mark.parametrize(
    "kwargs",
    [{"lr": -1}, {"betas": (1.1, 0.9)}, {"init_agreement": 2.0}, {"winsorize": 1.0},
     {"noise_level": -0.1}, {"weight_decay": -1.0}, {"winsorize_samples": 0}],
)
def test_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        Cat([torch.nn.Parameter(torch.ones(1))], **kwargs)


def test_weight_decay_skews_step_towards_zero():
    p = torch.nn.Parameter(torch.tensor([1.0, -1.0, 1.0, -1.0]))
    opt = Cat([p], lr=0.1, weight_decay=0.5, init_agreement=1.0, noise_level=0.0,
              winsorize=0.0, betas=(0.9, 0.97))
    p.grad = torch.tensor([1.0, 1.0, -1.0, -1.0])
    opt.step()
    step = p.detach() - torch.tensor([1.0, -1.0, 1.0, -1.0])
    s = (0.9 * 1.0 + 0.1 * 0.5) ** 2  # zero momentum -> agreement 0.5
    # Towards zero: lr * s * (1 + wd); away from zero: lr * s * (1 - wd).
    expected = 0.1 * s * torch.tensor([-1.5, -0.5, 0.5, 1.5])
    assert torch.allclose(step, expected)


def test_first_step_is_symmetric_in_gradient_sign():
    p = torch.nn.Parameter(torch.zeros(4))
    opt = Cat([p], lr=0.1, weight_decay=0.0, noise_level=0.0, winsorize=0.0)
    p.grad = torch.tensor([1.0, -1.0, 2.0, -2.0])
    opt.step()
    assert torch.allclose(p.detach().abs(), torch.full((4,), 0.1 * 0.25))  # s = 0.5 ** 2


def test_zero_gradient_relaxes_agreement_to_neutral():
    p = torch.nn.Parameter(torch.ones(2))
    opt = Cat([p], init_agreement=1.0, noise_level=0.0, betas=(0.9, 0.97))
    for _ in range(200):
        p.grad = torch.tensor([0.0, 1.0])
        opt.step()
    a = opt.state[p]["agreement"]
    assert abs(a[0].item() - 0.5) < 0.01  # never-seen gradient: unknown
    assert a[1].item() > 0.99  # consistently agreeing


def test_sampled_winsorize_matches_exact_fraction():
    from cat_optim.optimizer import _winsorize

    torch.manual_seed(0)
    g = torch.randn(512, 1024) / torch.rand(512, 1024).clamp_min(1e-3).sqrt()
    exact = _winsorize(g, 0.05, None, 0)
    sampled = _winsorize(g, 0.05, 16384, 3)
    frac = lambda w: (w.abs() < g.abs()).float().mean().item()
    assert abs(frac(exact) - 0.05) < 1e-3
    assert abs(frac(sampled) - 0.05) < 5e-3


def test_small_tensors_use_exact_quantile():
    from cat_optim.optimizer import _winsorize

    g = torch.randn(1000)
    assert torch.equal(_winsorize(g, 0.05, 16384, 7), _winsorize(g, 0.05, None, 0))


def test_bfloat16_params_keep_fp32_state():
    p = torch.nn.Parameter(torch.ones(8, dtype=torch.bfloat16))
    opt = Cat([p], noise_level=0.0, betas=(0.9, 0.97))
    for _ in range(300):
        p.grad = torch.ones(8, dtype=torch.bfloat16)
        opt.step()
    st = opt.state[p]
    assert p.dtype == torch.bfloat16
    assert st["momentum"].dtype == torch.float32 and st["agreement"].dtype == torch.float32
    assert st["agreement"].min().item() > 0.99  # a bf16 EMA would stall near 0.98
    assert st["step"] == 300


def test_float64_params_keep_float64_state():
    p = torch.nn.Parameter(torch.ones(3, dtype=torch.float64))
    opt = Cat([p])
    p.grad = torch.ones(3, dtype=torch.float64)
    opt.step()
    assert opt.state[p]["momentum"].dtype == torch.float64


def test_state_dtype_none_and_strings():
    p = torch.nn.Parameter(torch.ones(3, dtype=torch.float64))
    opt = Cat([p], state_dtype=None)
    p.grad = torch.ones(3, dtype=torch.float64)
    opt.step()
    assert opt.state[p]["momentum"].dtype == torch.float64
    assert Cat([p], state_dtype="bfloat16").state_dtype == torch.bfloat16
    with pytest.raises(ValueError):
        Cat([p], state_dtype="nope")


def test_load_state_dict_keeps_fp32_state_for_bf16_params():
    torch.manual_seed(0)
    p = torch.nn.Parameter(torch.randn(16, dtype=torch.bfloat16))
    opt = Cat([p], noise_level=0.0)
    for _ in range(5):
        p.grad = torch.randn(16).to(torch.bfloat16)
        opt.step()
    saved = copy.deepcopy(opt.state_dict())
    q = torch.nn.Parameter(p.detach().clone())
    opt2 = Cat([q], noise_level=0.0)
    opt2.load_state_dict(saved)
    for key in ("momentum", "agreement"):
        assert opt2.state[q][key].dtype == torch.float32
        assert torch.equal(opt2.state[q][key], opt.state[p][key])  # no bf16 rounding
    assert opt2.state[q]["step"] == 5
    # Resumed steps match the original optimizer exactly.
    g = torch.randn(16).to(torch.bfloat16)
    p.grad, q.grad = g.clone(), g.clone()
    opt.step()
    opt2.step()
    assert torch.equal(p, q)


def test_defaults():
    """Paper defaults: betas (0.95, 0.99), winsorization off (dev-set re-test 2026-12)."""
    p = torch.nn.Parameter(torch.ones(3))
    g = Cat([p]).param_groups[0]
    assert g["betas"] == (0.95, 0.99) and g["winsorize"] == 0.0
    assert g["lr"] == 5e-4 and g["weight_decay"] == 0.05 and g["noise_level"] == 0.2
