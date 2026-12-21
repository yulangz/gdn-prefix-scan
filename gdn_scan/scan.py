"""Differentiable exclusive scan of right-acting affine maps."""

import torch
from .plans import Plan


def _check(m, b, seed):
    if m.ndim != 4 or b.ndim != 4 or seed.ndim != 3:
        raise ValueError("Expected [P,H,K,K], [P,H,V,K], [H,V,K]")
    n, h, k, d = m.shape
    if (
        min(n, h, k, b.size(-2)) < 1
        or k != d
        or b.shape[:2] != (n, h)
        or b.size(-1) != k
        or b.shape[1:] != seed.shape
    ):
        raise ValueError("Incompatible segment, head or state dimensions")
    if not all(t.device == m.device and t.dtype == m.dtype for t in (b, seed)) or m.dtype not in (
        torch.float32,
        torch.float64,
    ):
        raise ValueError("All summaries and the seed must share a device and FP32 or FP64 dtype")


def _prefix(m, b, x, radix, depth):
    """Portable schedule; only the final group can be shorter than radix."""
    if not depth:
        out = [x]
        for i in range(len(m) - 1):
            out.append(out[-1] @ m[i] + b[i])
        return torch.stack(out)
    # Summaries for all groups except the last. Its outgoing state is unused.
    groups = (len(m) - 1) // radix
    g_m = m[: groups * radix].unflatten(0, (groups, radix))
    g_b = b[: groups * radix].unflatten(0, (groups, radix))
    a, d = g_m[:, 0], g_b[:, 0]
    for j in range(1, radix):
        a, d = a @ g_m[:, j], d @ g_m[:, j] + g_b[:, j]
    # The final slot is never multiplied in an exclusive scan.
    inputs = _prefix(torch.cat((a, a[:1])), torch.cat((d, d[:1])), x, radix, depth - 1)
    chunks = []
    for i, start in enumerate(range(0, len(m), radix)):
        chunks.append(_prefix(m[start : start + radix], b[start : start + radix], inputs[i], 0, 0))
    return torch.cat(chunks)


def reference(m, b, initial, plan="serial", *, reverse=False):
    """Unquantized Torch reference. The plan controls grouping only."""
    _check(m, b, initial)
    plan = Plan.parse(plan)
    plan.levels(len(m))
    if reverse:
        return _prefix(m.flip(0).mT, b.flip(0), initial, plan.radix, plan.depth).flip(0)
    return _prefix(m, b, initial, plan.radix, plan.depth)


def _adjoint(m, prefixes, grad, plan, runner):
    """VJP for X[i+1]=X[i]@M[i]+B[i], including the exclusive end condition."""
    outgoing = runner(m, grad, torch.zeros_like(grad[0]), plan, True)
    dm = prefixes.mT @ outgoing
    db = outgoing
    dseed = grad[0] + outgoing[0] @ m[0].mT
    return dm, db, dseed


class _Native(torch.autograd.Function):
    @staticmethod
    def forward(ctx, m, b, seed, plan):
        from ._cuda import run

        x = run(m, b, seed, plan, False)
        ctx.save_for_backward(m, x)
        ctx.plan = plan
        return x

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        from ._cuda import run

        m, x = ctx.saved_tensors
        return *_adjoint(m, x, grad, ctx.plan, run), None


def exclusive_scan(m, b, initial, plan="serial", *, backend="torch"):
    """Return the P entering states of P ordered transforms, starting at initial.

    The last transform is not consumed. Native CUDA runs use the reverse
    scan for first-order derivatives. For mixed arithmetic the VJP models
    the underlying linear recurrence, not the derivative of rounding.
    """
    if backend == "torch":
        return reference(m, b, initial, plan)
    if backend != "cuda":
        raise ValueError("backend must be 'torch' or 'cuda'")
    _check(m, b, initial)
    if not m.is_cuda:
        raise ValueError("Native backend requires CUDA tensors")
    plan = Plan.parse(plan)
    plan.levels(len(m))
    return _Native.apply(m, b, initial, plan)
