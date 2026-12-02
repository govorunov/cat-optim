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
    x, target, _ = _train(dict(lr=0.05, noise_level=0.0))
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
    a, _, _ = _train(dict(lr=0.01, noise_level=0.3, weight_decay=0.01), steps=50, seed=1)
    b, _, _ = _train(dict(lr=0.01, noise_level=0.3, weight_decay=0.01), steps=50, seed=1)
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
              lr=0.1, init_agreement=0.0, noise_level=0.0, weight_decay=0.0)
    a.grad = torch.ones(4)
    b.grad = torch.ones(4)
    opt.step()
    # Fresh momentum is 0, so the first step moves a by lr * ((1 - beta1) * 1) ** 2
    # (throttled) and b by lr * 1 ** 2 (full step).
    assert torch.allclose(a.detach(), torch.full((4,), 1 - 0.1 * 0.01))
    assert torch.allclose(b.detach(), torch.full((4,), 1 - 0.1))


@pytest.mark.parametrize(
    "kwargs",
    [dict(lr=-1), dict(betas=(1.1, 0.9)), dict(init_agreement=2.0), dict(winsorize=1.0),
     dict(noise_level=-0.1), dict(weight_decay=-1.0)],
)
def test_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        Cat([torch.nn.Parameter(torch.ones(1))], **kwargs)


def test_weight_decay_skews_step_towards_zero():
    p = torch.nn.Parameter(torch.tensor([1.0, -1.0, 1.0, -1.0]))
    opt = Cat([p], lr=0.1, weight_decay=0.5, init_agreement=1.0, noise_level=0.0,
              winsorize=0.0, betas=(0.9, 0.97))
    # Zero momentum: elements with g > 0 agree (s = 1), elements with g < 0 get s = 0.9**2.
    p.grad = torch.tensor([1.0, 1.0, -1.0, -1.0])
    opt.step()
    step = (p.detach() - torch.tensor([1.0, -1.0, 1.0, -1.0]))
    # g > 0: step direction -1. Towards zero for p = 1 (1 + wd), away for p = -1 (1 - wd).
    assert torch.allclose(step[:2], torch.tensor([-0.1 * 1.5, -0.1 * 0.5]))
    s = 0.9**2
    assert torch.allclose(step[2:], torch.tensor([0.1 * s * 0.5, 0.1 * s * 1.5]))
