import pytest
import torch

from gdn_scan.gdn import recurrent, sample, segmented
from gdn_scan.plans import Plan, PRESETS, choices, cuts, segments
from gdn_scan.scan import _adjoint, exclusive_scan, reference


@pytest.fixture(autouse=True, scope="module")
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def transforms(n):
    rand = torch.Generator().manual_seed(41)

    def normal(*s):
        return torch.randn(s, dtype=torch.float64, generator=rand)

    return (
        (torch.eye(4) + 0.1 * normal(n, 2, 4, 4)).requires_grad_(),
        normal(n, 2, 3, 4).requires_grad_(),
        normal(2, 3, 4).requires_grad_(),
    )


@pytest.mark.parametrize("n,depth", [(5, 1), (8, 1), (9, 1), (17, 2), (35, 2), (74, 2)])
@pytest.mark.parametrize("reverse", [False, True])
def test_grouping_and_order(n, depth, reverse):
    m, b, seed = transforms(n)
    plan = Plan(0, 2, 32, 16, 4, depth)
    out = reference(m, b, seed, plan, reverse=reverse)
    x = seed
    for i in reversed(range(n)) if reverse else range(n):
        torch.testing.assert_close(out[i], x)
        x = x @ (m[i].mT if reverse else m[i]) + b[i]


@pytest.mark.parametrize("plan", ["serial", "tree", "mixed", "mixed9", "0.2.32.16.3.2"])
def test_vjp(plan):
    m, b, seed = transforms(13)
    x = exclusive_scan(m, b, seed, plan)
    upstream = torch.sin(x.detach())
    expected = torch.autograd.grad(x, (m, b, seed), upstream)

    def reverse(m, b, s, p, r):
        return reference(m, b, s, p, reverse=r)

    got = _adjoint(m, x.detach(), upstream, plan, reverse)
    for a, r in zip(got, expected, strict=True):
        torch.testing.assert_close(a, r)
    assert not got[0][-1].any() and not got[1][-1].any()


@pytest.mark.parametrize("h", [2, 4, 8])
@pytest.mark.parametrize(
    "plan,span", [("serial", 1), ("serial", 64), ("tree", 4), ("0.2.32.16.2.2", 3)]
)
def test_gdn_with_ragged_tail(h, plan, span):
    inputs = sample(23, 2, h, width=5)
    y = recurrent(*inputs)
    z = segmented(*inputs, span=span, plan=plan)
    grads = tuple(t.detach().cos() for t in y)
    baseline = (*y, *torch.autograd.grad(y, inputs, grads))
    candidate = (*z, *torch.autograd.grad(z, inputs, grads))
    for a, b in zip(candidate, baseline, strict=True):
        torch.testing.assert_close(a, b, atol=2e-12, rtol=2e-12)


def test_shapes_and_failure_modes():
    m, b, s = transforms(4)
    torch.testing.assert_close(reference(m[:1], b[:1], s)[0], s)
    for invalid in [
        "bad",
        "0.2.0.0.0.1",
        "9.2.264.232.4.1",
        "0.2.32.16.4.1",
        "0.0.0.0.0.0",
        "0.1.32.32.4.8",
    ]:
        with pytest.raises(ValueError):
            exclusive_scan(m, b, s, invalid)
    with pytest.raises(ValueError):
        exclusive_scan(m, b[:2], s)
    with pytest.raises(ValueError):
        exclusive_scan(m.float(), b, s)
    with pytest.raises(ValueError):
        exclusive_scan(m, b, s, backend="cuda")
    with pytest.raises(ValueError):
        segmented(*sample(), span=0)
    with pytest.raises(ValueError):
        Plan.parse("serial").scratch_bytes(2**30, 8)


def test_all_launch_schedules(monkeypatch):
    from gdn_scan import _cuda

    class Space:
        def __init__(self, size):
            self.size = size

        def numel(self):
            return self.size

        def data_ptr(self):
            return 0x100000

    ops = []

    def stage(*args):
        ops.append(args)
        return 0

    monkeypatch.setattr(_cuda, "_stage", lambda *_: stage)
    for n in (19, 74):
        for heads in (2, 4, 8):
            for tag in [
                *PRESETS.values(),
                *(tag for tags in choices(n, heads).values() for tag in tags),
            ]:
                p = Plan.parse(tag)
                for rev in (True, False):
                    ops.clear()
                    scratch = Space(p.scratch_bytes(n, heads, rev))
                    _cuda.launch(0, p, 16, 32, 48, 64, n, heads, rev, scratch, 112)
                    roles = [z[11] for z in ops]
                    assert (
                        roles
                        == ([3] if rev and p.precision == 0 else [])
                        + [0] * p.depth
                        + ([4] if p.root >= 400 else [])
                        + [1]
                        + [2] * p.depth
                    )
                    assert all(len(z) == 16 and z[-1] == 112 for z in ops)
                    assert all(z[9] == (rev and z[6] == n) for z in ops if z[11] != 3)
    assert len(cuts(2, 64)) == 7
    assert segments(2, 64, 48) == 47
    assert segments(2, 128, 0) == 74
