"""Check ordered scans and first-order gradients against CPU FP64. CUDA is opt-in."""

import argparse
import torch

from .plans import PRESETS
from .scan import exclusive_scan
from .gdn import sample, segmented, recurrent


def _rel(a, b):
    return float((a.detach().cpu().double() - b).norm() / b.norm().clamp_min(1e-24))


def _eval(fn, args, grads):
    outputs = fn(*args)
    derivatives = torch.autograd.grad(outputs, args, grads)
    return tuple(t.detach().double().cpu() for t in (*outputs, *derivatives))


def _check(label, actual, reference, tolerance):
    errs = [_rel(a, b) for a, b in zip(actual, reference, strict=True)]
    if not all(e <= tolerance for e in errs):
        raise AssertionError(f"{label} relative L2 failed: {errs}")
    print(f"{label:16} max relative L2 {max(errs):.4g}, {len(errs)} tensors")


def verify_scan(cuda=False, plans=None, rounds=0):
    if rounds and not cuda:
        raise ValueError("CUDA timing requires --cuda")
    gen = torch.Generator().manual_seed(77)
    size = 128 if cuda else 8
    shape = (19, 2, size, size)

    def rand(dims):
        return torch.randn(*dims, generator=gen, dtype=torch.float32)

    # Nonsymmetric matrices with stable dynamics. Preserve identical input
    # values between reference and candidate.
    inputs = (0.95 * torch.eye(size) + 0.002 * rand(shape), rand(shape), rand(shape[1:]))
    grad = rand(shape)
    ref_inputs = tuple(u.double().requires_grad_() for u in inputs)
    target = _eval(lambda *x: (exclusive_scan(*x),), ref_inputs, (grad.double(),))
    device = "cuda" if cuda else "cpu"
    dtype = torch.float32 if cuda else torch.float64
    x = tuple(u.to(device=device, dtype=dtype).requires_grad_() for u in inputs)
    dy = (grad.to(device=device, dtype=dtype),)
    if cuda:
        from . import _cuda

        _cuda.checked_device(x[0].device)
        torch.backends.cuda.matmul.allow_tf32 = False
    captures = {}
    for plan in plans or PRESETS:

        def op(*args, plan=plan):
            return (exclusive_scan(*args, plan, backend="cuda" if cuda else "torch"),)

        actual = _eval(op, x, dy)
        tolerance = 1e-11 if not cuda else (1e-5 if plan in ("tree", "serial") else 0.02)
        _check(plan, actual, target, tolerance)
        if rounds:
            # Time only the forward scan. The last transform has no output here.
            with torch.no_grad():
                for _ in range(3):
                    op(*x)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    y = op(*x)
                captures[plan] = (graph, y)
    if captures:
        from .benchmark import measure
        from statistics import median

        times = measure({k: g.replay for k, (g, _) in captures.items()}, rounds, 77, 4)
        for name, t in times.items():
            print(f"scan only F, P=19 H=2, {name:9} {median(t):.3f} us")


def verify_gdn():
    x = sample()
    grad = (x[2].detach(), x[-1].detach())
    ref = _eval(recurrent, x, grad)
    for p in ("serial", "tree"):
        _check("GDN " + p, _eval(lambda *a: segmented(*a, span=4, plan=p), x, grad), ref, 1e-11)


def verify_frontend(fp32_only=False):
    """Compare public GDN and its decomposition to a short independent FP64 replay."""
    from .frontend import baseline, piecewise
    from functools import partial

    # Start the reference from exactly the same BF16/FP32 values as the GPU.
    host = sample(384, 2, 2, 128, grad=False, dtype=torch.float32, model_dtypes=True)
    gen = torch.Generator().manual_seed(941)
    grads = tuple(torch.randn(t.shape, generator=gen, dtype=t.dtype) for t in (host[2], host[-1]))
    ref = _eval(
        recurrent,
        tuple(t.double().requires_grad_() for t in host),
        tuple(t.double() for t in grads),
    )
    x = tuple(t.cuda().requires_grad_() for t in host)
    dy = tuple(t.cuda() for t in grads)
    _check("cuDNN", _eval(baseline, x, dy), ref, 0.1)
    for p in ("serial", "tree") if fp32_only else PRESETS:
        op = partial(piecewise, span=64, plan=p)
        _check("public " + p, _eval(op, x, dy), ref, 0.1)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cuda", action="store_true")
    cli.add_argument("--fp32-only", action="store_true")
    cli.add_argument(
        "--frontend", action="store_true", help="Also check public cuDNN calls against FP64"
    )
    cli.add_argument("--rounds", type=int, default=0, help="Also time forward scan replays on CUDA")
    args = cli.parse_args()
    if args.frontend and not args.cuda:
        cli.error("--frontend requires --cuda")
    if args.rounds < 0 or (args.rounds and not args.cuda):
        cli.error("Use --cuda and positive --rounds to time forward scans")
    verify_gdn()
    if not args.cuda:
        print("Torch CPU FP64: schedule grouping only. No reduced-precision emulation.")
        verify_scan(plans=("serial", "tree"))
        return
    with torch.cuda.stream(torch.cuda.Stream()):
        verify_scan(True, ("serial", "tree") if args.fp32_only else None, args.rounds)
        if args.frontend:
            verify_frontend(args.fp32_only)


if __name__ == "__main__":
    main()
