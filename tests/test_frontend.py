"""Exercise the glue on CPU with independent mathematical summaries, never a mock timer."""

import pytest
import torch
from gdn_scan.frontend import _Piecewise, cuts_for
from gdn_scan.gdn import recurrent, sample
from gdn_scan.frost import _layout, _override
from gdn_scan.plans import Plan


class Stub:
    @staticmethod
    def gated_delta_net(q, k, v, g, beta, cu_seqlens, initial_state, output_final_state):
        spans = zip(cu_seqlens, cu_seqlens[1:], initial_state)
        rows = [recurrent(q[i:j], k[i:j], v[i:j], g[i:j], beta[i:j], s) for i, j, s in spans]
        return torch.cat([y for y, _ in rows]), torch.stack([h for _, h in rows])

    @staticmethod
    def gated_delta_net_summary(k, v, g, beta, cu):
        eye = torch.eye(k.shape[-1], dtype=k.dtype).repeat(v.shape[1], 1, 1)

        def ends(initial):
            return Stub.gated_delta_net(
                k, k, v, g, beta, cu, initial.repeat(len(cu) - 1, 1, 1, 1), True
            )[1]

        bias = ends(eye * 0)
        return bias, ends(eye) - bias

    @staticmethod
    def gated_delta_net_summary_bwd(q, k, g, beta, dy, cu):
        with torch.enable_grad():
            seed = q.new_zeros(len(cu) - 1, dy.size(1), dy.size(-1), q.size(-1), requires_grad=True)
            y, _ = Stub.gated_delta_net(q, k, torch.zeros_like(dy), g, beta, cu, seed, True)
            return torch.autograd.grad(y, seed, dy)[0]


@pytest.mark.parametrize("plan", ["serial", "tree"])
@pytest.mark.parametrize("loss", ["both", "output", "final"])
def test_public_summary_glue(plan, loss):
    args = sample(27, 2, 4, 4)
    expected = recurrent(*args)
    actual = _Piecewise.apply(*args, cuts_for(27, 5, "cpu"), Plan.parse(plan), Stub, True)

    def evaluate(out):
        use = out[:1] if loss == "output" else out[1:] if loss == "final" else out
        return (
            *out,
            *torch.autograd.grad(
                sum(t.square().sum() for t in use), args, allow_unused=True, materialize_grads=True
            ),
        )

    for a, b in zip(evaluate(actual), evaluate(expected), strict=True):
        torch.testing.assert_close(a, b, atol=2e-12, rtol=2e-12)


def test_layout_rejections_and_restoration():
    from types import SimpleNamespace

    obj = SimpleNamespace(chain=True, batch_invariant=False, pieces=8, b_t=64, unit_chunks=1)
    ws = torch.zeros(128, dtype=torch.uint8)
    obj.workspace_regions = [("state_m", 0, "float32", (8, 2, 128, 128))]
    with pytest.raises(RuntimeError, match="Invalid region"):
        _layout(ws, obj, 2, 8, True)
    with pytest.raises(RuntimeError, match="State layout"):
        with _override(obj, workspace_regions=[("state_m", 0, "float16", (8, 2, 128, 128))]):
            _layout(ws, obj, 2, 8, True)
    assert obj.workspace_regions[0][2] == "float32"
