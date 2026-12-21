"""A portable single-sequence GDN and an independent token-by-token oracle."""

import torch
from .scan import exclusive_scan


def _validate(q, k, v, g, beta, state):
    if q.ndim != 3 or v.ndim != 3 or q.shape != k.shape:
        raise ValueError("Expected token-major Q, K and V")
    n, h, d = q.shape
    t, hv, dv = v.shape
    if (
        min(n, h, d, hv, dv) < 1
        or t != n
        or hv % h
        or g.shape != (n, hv)
        or beta.shape != g.shape
        or state.shape != (hv, dv, d)
    ):
        raise ValueError("Check head ratio, token count and [Hv,V,K] state")
    if state.dtype not in (torch.float32, torch.float64):
        raise ValueError("State must be FP32 or FP64")
    if any(x.device != state.device or not x.is_floating_point() for x in (q, k, v, g, beta)):
        raise ValueError("Inputs must be floating point and on the same device")


def _expand(q, k, v, g, beta, state):
    _validate(q, k, v, g, beta, state)
    ratio = v.size(1) // q.size(1)
    return tuple(
        x.to(state.dtype)
        for x in (q.repeat_interleave(ratio, 1), k.repeat_interleave(ratio, 1), v, g, beta)
    )


def recurrent(q, k, v, g, beta, initial):
    """Direct recurrence, with no segment construction. All computations use state dtype."""
    q, k, v, g, beta = _expand(q, k, v, g, beta, initial)
    x = initial
    ys = []
    for j in range(len(q)):
        x = g[j].exp()[:, None, None] * x
        residual = v[j] - (x @ k[j].unsqueeze(-1)).squeeze(-1)
        x = x + beta[j][:, None, None] * residual.unsqueeze(-1) * k[j].unsqueeze(-2)
        ys.append((x @ q[j].unsqueeze(-1)).squeeze(-1))
    return torch.stack(ys) * q.size(-1) ** -0.5, x


def segmented(q, k, v, g, beta, initial, *, span, plan="serial", backend="torch"):
    """Summarize, scan, replay. Each summary acts on row-oriented [V,K] states.

    Uses ordinary PyTorch for the within-segment work. This is an integration
    example, not the fused FROST pipeline used for the archived timings.
    """
    if type(span) is not int or span < 1:
        raise ValueError("span must be a positive integer")
    q, k, v, g, beta = _expand(q, k, v, g, beta, initial)
    n, h, d = q.shape
    span = min(n, span)
    pieces = (n + span - 1) // span

    def split(x):
        pad = pieces * span - n
        if pad:
            x = torch.cat((x, x.new_zeros((pad, *x.shape[1:]))))
        return x.unflatten(0, (pieces, span)).transpose(0, 1)

    qs, ks, vs, gs, bs = map(split, (q, k, v, g, beta))
    ks = ks.unsqueeze(-1)
    scale = gs.exp()[..., None, None]
    weight = bs[..., None, None]

    def advance(x, t):
        y = x * scale[t]
        residual = vs[t].unsqueeze(-1) - y @ ks[t]
        return y + weight[t] * residual @ ks[t].mT

    m = torch.eye(d, dtype=initial.dtype, device=initial.device).expand(pieces, h, d, d)
    b = initial.new_zeros((pieces, *initial.shape))
    for t in range(span):
        m = m * scale[t]
        m = m - weight[t] * (m @ ks[t]) @ ks[t].mT
        b = advance(b, t)
    x = exclusive_scan(m, b, initial, plan, backend=backend)
    replay = []
    for t in range(span):
        x = advance(x, t)
        replay.append((x @ qs[t].unsqueeze(-1)).squeeze(-1))
    out = torch.stack(replay, dim=1).flatten(0, 1)[:n]
    return out * d**-0.5, x[-1]


def sample(
    tokens=23,
    key_heads=1,
    value_heads=2,
    width=8,
    *,
    device="cpu",
    seed=123,
    dtype=torch.float64,
    grad=True,
    model_dtypes=False,
):
    """Deterministic synthetic Q,K,V, log decay, update strength, and initial state."""
    gen = torch.Generator(device=device).manual_seed(seed)

    def normal(*shape):
        return torch.randn(*shape, device=device, dtype=dtype, generator=gen)

    def unit():
        return torch.nn.functional.normalize(normal(tokens, key_heads, width), dim=-1)

    q, k = unit(), unit()
    v = normal(tokens, value_heads, width)
    g = -0.015 * normal(tokens, value_heads).sigmoid()
    b = normal(tokens, value_heads).sigmoid()
    x = 0.04 * normal(value_heads, width, width)
    if model_dtypes:
        q, k, v, b = [a.bfloat16() for a in (q, k, v, b)]
        g, x = g.float(), x.float()
    return tuple(a.contiguous().requires_grad_(grad) for a in (q, k, v, g, b, x))
