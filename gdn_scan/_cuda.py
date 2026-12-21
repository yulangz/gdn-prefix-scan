"""Low-level launch ABI for preallocated FP32 scan buffers."""

import ctypes as ct
from functools import lru_cache
from .build import destination
from .plans import Plan, PACKED

PTR, INT = ct.c_void_p, ct.c_int


@lru_cache(None)
def _module(path):
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing. Run python -m gdn_scan.build first.")
    module = ct.CDLL(str(path))
    module.stage.argtypes = [PTR] * 6 + [INT] * 9 + [PTR]
    module.stage.restype = INT
    return module


def _check(status):
    if status:
        raise RuntimeError(f"CUDA stage returned {status}")


@lru_cache(None)
def _stage(device, path, width):
    # Dynamic shared memory limits must be configured per device, before capture.
    stage = _module(path).stage
    _check(stage(*([None] * 6), 4, 1, 2, 0, 0, 1, 4, width, 1, None))
    return stage


def _path(prec, width):
    name = "f0" if width < 100 else ("t" if 200 <= width < 400 else "w") + str(prec)
    return destination().resolve() / (name + ".so")


def prepare(device, plan):
    """Call on the current device and outside stream capture."""
    for width in {plan.root, plan.up, plan.down} - {0}:
        _stage(device, _path(plan.precision, width), width)


def checked_device(device):
    import torch

    if torch.cuda.get_device_capability(device) != (10, 3):
        raise RuntimeError("The native build targets sm_103a only")
    return torch.cuda.current_device() if device.index is None else device.index


def launch(device, plan, m, b, x, seed, n, heads, reverse, tmp, stream):
    """Run rise -> root -> scatter, with no intermediate host synchronizations.

    m, b and x are [P,H,128,128] addresses. seed is stored transposed
    [H,K,V]. Nothing passed here may be freed until the stream is done.
    """
    plan = Plan.parse(plan)
    sizes = plan.levels(n)
    needed = plan.scratch_bytes(n, heads, reverse)
    if needed and (tmp is None or tmp.numel() < needed):
        raise ValueError("Insufficient scan workspace")
    if not all((m, b, x, seed)) or any(addr % 16 for addr in (m, b, x, seed)) or x in (b, m):
        raise ValueError("Missing, misaligned or aliased scan pointers")
    ptr = tmp.data_ptr() if needed else 0
    start = ptr
    stride = heads * 65536

    def go(child, parent, role, rev, radix, width):
        stage = _stage(device, _path(plan.precision, width), width)
        _check(
            stage(
                *child[:3],
                *parent[:3],
                child[3],
                parent[3],
                heads,
                int(rev),
                0,
                role,
                radix,
                width,
                0,
                stream,
            )
        )

    if reverse and not plan.precision:
        go((m, None, ptr, n), (None, None, None, 0), 3, False, 0, plan.root)
        m = ptr
        ptr += n * stride
    levels = [(m, b, x, n)]
    for j, groups in enumerate(sizes[1:]):
        size = (groups - 1) * stride
        parent = (ptr, ptr + size, ptr + size * 2, groups)
        ptr += size * 3 + stride
        go(levels[-1], parent, 0, reverse and j == 0, plan.radix, plan.up)
        levels.append(parent)
    root = levels[-1]
    if plan.root in PACKED:
        go(root, (ptr, None, None, 0), 4, reverse and not plan.depth, 1, plan.root)
        root = (ptr, *root[1:])
        ptr += root[3] * heads * (98304 if plan.precision == 9 else 65536)
    go(root, (None, None, seed, 1), 1, reverse and not plan.depth, root[3], plan.root)
    for j in reversed(range(plan.depth)):
        go(levels[j], levels[j + 1], 2, reverse and j == 0, plan.radix, plan.down)
    if ptr - start != needed:
        raise RuntimeError("Workspace accounting mismatch")


def run(m, b, initial, plan, reverse):
    import torch

    from .scan import _check

    _check(m, b, initial)
    n, heads = m.shape[:2]
    if m.shape[-2:] != (128, 128) or b.shape[-2:] != (128, 128) or m.dtype != torch.float32:
        raise ValueError("Native inputs require K=V=128 and FP32")
    with torch.cuda.device(m.device):
        dev = checked_device(m.device)
        prepare(dev, plan)
        m, b = m.contiguous(), b.contiguous()
        transposed = initial.mT.contiguous()
        out = torch.empty_like(b)
        tmp = torch.empty(plan.scratch_bytes(n, heads, reverse), dtype=torch.uint8, device=m.device)
        stream = torch.cuda.current_stream()
        for t in (m, b, transposed):
            t.record_stream(stream)
        launch(
            dev,
            plan,
            m.data_ptr(),
            b.data_ptr(),
            out.data_ptr(),
            transposed.data_ptr(),
            n,
            heads,
            reverse,
            tmp,
            stream.cuda_stream,
        )
        return out
