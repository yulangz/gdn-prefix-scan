"""Optional public cuDNN Frontend integration. No graph inspection or patching."""

import torch
from . import _cuda
from .gdn import _validate
from .plans import Plan
from .scan import reference


def _ops():
    from cudnn.linear_attention import ops

    return ops


def cuts_for(tokens, span, device):
    if type(span) is not int or span <= 0 or not 0 < tokens < 2**31:
        raise ValueError("Expected a positive span and a nonempty int32 sequence")
    boundaries = torch.arange((tokens + span - 1) // span + 1, device=device, dtype=torch.int64)
    return (boundaries * span).clamp_max(tokens).int()


def baseline(q, k, v, g, beta, initial):
    """One unsplit GDN invocation with a [H,V,K] state at the public boundary."""
    _validate(q, k, v, g, beta, initial)
    cu = cuts_for(len(q), len(q), q.device)
    y, ht = _ops().gated_delta_net(
        q, k, v, g, beta, cu_seqlens=cu, initial_state=initial[None], output_final_state=True
    )
    return y, ht[0]


def _apply(m, b, seed, plan, reverse):
    if m.is_cuda:
        return _cuda.run(m, b, seed, plan, reverse)
    return reference(m, b, seed, plan, reverse=reverse)


class _Piecewise(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, g, beta, initial, cu, plan, ops, train):
        # The public state-only summaries do not have an autograd formula.
        bias, m = ops.gated_delta_net_summary(k, v, g, beta, cu)
        x = _apply(m, bias, initial, plan, False)
        with torch.set_grad_enabled(train):
            args = tuple(t.detach().requires_grad_(train) for t in (q, k, v, g, beta, x))
            y, ht = ops.gated_delta_net(
                *args[:5], cu_seqlens=cu, initial_state=args[5], output_final_state=True
            )
        if train:
            ctx.save_for_backward(*args, y, ht, m, cu)
            ctx.plan = plan
            ctx.ops = ops
        return y.detach(), ht[-1].detach()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy, dht):
        q, k, v, g, beta, x, y, ht, m, cu = ctx.saved_tensors
        dy = dy.contiguous()
        # dY contributes one additive term per piece. The outgoing adjoints
        # are the exclusive reverse scan seeded by the final-state gradient.
        db = ctx.ops.gated_delta_net_summary_bwd(q, k, g, beta, dy, cu)
        tails = _apply(m, db, dht.contiguous(), ctx.plan, True)
        dq, dk, dv, dg, dbeta, dx = torch.autograd.grad((y, ht), (q, k, v, g, beta, x), (dy, tails))
        return dq, dk, dv, dg, dbeta, dx[0], None, None, None, None


def piecewise(q, k, v, g, beta, initial, *, span, plan="serial"):
    """Public summary APIs plus an independent scan and a segmented GDN call.

    The mathematical inputs share the layout of gdn_scan.gdn.recurrent.
    This path does not use the historical replay adapter.
    """
    _validate(q, k, v, g, beta, initial)
    if not q.is_cuda or q.size(-1) != 128 or v.size(-1) != 128 or initial.dtype != torch.float32:
        raise ValueError("Public CUDA path requires K=V=128 and an FP32 state")
    if not (
        q.dtype == k.dtype == v.dtype == beta.dtype == torch.bfloat16 and g.dtype == torch.float32
    ):
        raise ValueError("Use BF16 Q/K/V/beta and FP32 log gates")
    if span % 64:
        raise ValueError("Use a multiple of 64 for the regular span")
    cu = cuts_for(len(q), span, q.device)
    plan = Plan.parse(plan)
    plan.levels(len(cu) - 1)
    args = (q, k, v, g, beta, initial)
    train = torch.is_grad_enabled() and any(t.requires_grad for t in args)
    return _Piecewise.apply(*args, cu, plan, _ops(), train)
