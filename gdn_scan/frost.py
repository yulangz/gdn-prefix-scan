"""Opt-in replay of the historical FROST integration. One process, thread and stream.

This module touches internal Python objects only during graph construction.
For normal calls use frontend.piecewise, which requires no internal hooks.
"""

from contextlib import contextmanager
import ctypes as ct
from functools import lru_cache, partial
import hashlib
import importlib
import inspect
import math
import os
from pathlib import Path
import threading

import torch
from . import _cuda
from .build import destination
from .plans import Plan, ceil

C = torch.cuda
_FE_HASHES = {
    "linear_attention/frost/common/piece_chain.py": "508861885f2a4f764b234bf7df7115d49b3b99d575a734d626fe72289b52f931",
    "linear_attention/ops/gdn.py": "7dc76a6944d809550c504d2149dc0397d9c4f34cd685e6167a77c69f268209a9",
    "linear_attention/frost/gdn_engine.py": "fc1bb0316db7196467bb359e759450a0e559bdb041181ed48d6c27c0a5df21ca",
}
_BINARY = "5a5207890d6de0f176d0580eb824e7381f5688b61bceaecf8c9a42fa1c937a5c"
_LOCK = threading.Lock()


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def verify_source(root):
    for name, digest in _FE_HASHES.items():
        require(
            hashlib.sha256((root / name).read_bytes()).hexdigest() == digest,
            f"Unsupported Frontend source: {name}",
        )


@lru_cache(None)
def _frontend():
    require(
        os.environ.get("CUDNN_FRONTEND_CPP_LAUNCHER") == "0",
        "Set CUDNN_FRONTEND_CPP_LAUNCHER=0 before importing cuDNN",
    )
    import cudnn
    from cudnn import cpp_launcher

    root = Path(cudnn.__file__).resolve().parent
    verify_source(root)
    matches = list(root.glob("_compiled_module*.so"))
    require(
        len(matches) == 1 and hashlib.sha256(matches[0].read_bytes()).hexdigest() == _BINARY,
        "Frontend extension differs from the recorded CPython 3.12 binary",
    )
    require(not cpp_launcher.ENABLED, "Disable the C++ launcher")
    api = importlib.import_module("cudnn.linear_attention.ops.gdn")
    pc = importlib.import_module("cudnn.linear_attention.frost.common.piece_chain")
    for m in (api, pc):
        require(
            Path(inspect.getfile(m)).resolve().is_relative_to(root), "Mixed Frontend installations"
        )
    return api, pc


@lru_cache(None)
def _driver():
    ct.CDLL("libcuda.so.1", mode=ct.RTLD_GLOBAL)
    lib = ct.CDLL(str((destination() / "graph.so").resolve()))
    p = ct.c_void_p
    lib.substitute.argtypes = [p, ct.c_int, ct.POINTER(p), ct.POINTER(p)]
    lib.play.argtypes = [p, p]
    lib.release.argtypes = [p]
    return lib


def _call(func, *args):
    status = func(*args)
    if status:
        raise RuntimeError(f"Graph adapter {func.__name__} failed: {status}")


@contextmanager
def _override(obj, **attrs):
    saved = {key: getattr(obj, key) for key in attrs}
    try:
        for k, v in attrs.items():
            setattr(obj, k, v)
        yield
    finally:
        for k, v in saved.items():
            setattr(obj, k, v)


def _layout(workspace, engine, heads, pieces, capture):
    require(engine.chain and not engine.batch_invariant, "Missing non-invariant FROST chain")
    require(
        engine.pieces == pieces and engine.unit_chunks * engine.b_t == 64,
        "Unexpected segment geometry",
    )
    require(getattr(engine, "state_head_divisor", 1) == 1, "Unsupported split-head state")
    for field in (
        "has_piece_transitions",
        "has_piece_states",
        "has_chunk_factors",
        "has_state_checkpoints",
        "output_context",
    ):
        require(not getattr(engine, field, False), f"Unexpected context: {field}")
    loc = {}
    for name, off, dtype, shape in engine.workspace_regions:
        if name in ("state_m", "state_h", "state_x", "state_g", "state_dx_end"):
            size = 4 * math.prod(shape)
            require(
                dtype == "float32" and tuple(shape[1:]) == (heads, 128, 128) and shape[0] >= pieces,
                "State layout changed",
            )
            require(0 <= off and off + size <= workspace.nbytes and off % 16 == 0, "Invalid region")
            loc[name] = workspace.data_ptr() + off
        if name == "cu_pieces" and not capture:
            require(dtype == "int32", "Expected int32 piece boundaries")
            loc["cuts"] = (
                workspace.view(torch.uint8)
                .flatten()[off : off + math.prod(shape) * 4]
                .view(torch.int32)
            )
    return loc


class _Flip(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.mT.contiguous()

    @staticmethod
    def backward(ctx, dx):
        return dx.mT.contiguous()


class Experiment:
    """Fixed-input CUDA graph benchmark. Use in a with-block on a side stream."""

    def __init__(self, inputs, grads, cap=0):
        q, k, v, g, beta, initial = inputs
        self.tokens, self.heads, _ = v.shape
        self.train = grads is not None
        self.device = _cuda.checked_device(q.device)
        require(
            self.device == C.current_device()
            and C.get_device_properties(self.device).multi_processor_count == 148,
            "Expected current 148-SM device",
        )
        require(
            q.shape == k.shape == (self.tokens, 2, 128)
            and v.shape[-1] == 128
            and self.heads in (2, 4, 8),
            "Unsupported head layout",
        )
        require(
            self.tokens % 1024 == 0 and self.tokens <= 2**20 and self.tokens >= 8192,
            "Expected 8K to 1024K in whole Ki tokens",
        )
        require(
            g.shape == beta.shape == v.shape[:2] and initial.shape == (self.heads, 128, 128),
            "Invalid state or gate",
        )
        require(
            (q.dtype, k.dtype, v.dtype, beta.dtype) == (torch.bfloat16,) * 4
            and initial.dtype == g.dtype == torch.float32,
            "Expected study dtypes",
        )
        require(
            all(z.device == q.device and z.is_contiguous() for z in inputs),
            "Expected contiguous inputs on one device",
        )
        self.stream = C.current_stream()
        require(self.stream != C.default_stream(), "Capture requires a non-default stream")
        self.x = tuple(
            a.detach().requires_grad_(self.train)
            for a in (*inputs[:5], initial.mT.contiguous()[None])
        )
        self.dy = None
        if self.train:
            dy, dht = grads
            require(
                dy.shape == v.shape
                and dy.dtype == v.dtype
                and dht.shape == initial.shape
                and dht.dtype == initial.dtype
                and dy.device == dht.device == q.device,
                "Invalid upstream gradients",
            )
            self.dy = (dy.contiguous(), dht.mT.contiguous()[None])
        self.cu = torch.tensor([0, self.tokens], device=q.device, dtype=torch.int32)
        self.cap = cap
        self.pieces = cap or min(148 // self.heads, max(16, self.tokens // 1024))
        require(3 <= self.pieces <= self.tokens // 64, "Invalid piece budget")
        step = 64 * ceil(self.tokens // 64, self.pieces)
        self.cuts = [*range(0, self.tokens, step), self.tokens]
        self.n = len(self.cuts) - 1
        self.jobs = []
        self.children = []
        self.executables = []
        self.pool = None
        self.ops = {}
        self.base = None

    def _run(self, api):
        with torch.set_grad_enabled(self.train):
            q, k, v, g, beta, x = self.x
            y, ht = api.gated_delta_net(
                q,
                k,
                v,
                g,
                beta,
                cu_seqlens=self.cu,
                initial_state=x.mT.contiguous(),
                output_final_state=True,
            )
            out = (y, _Flip.apply(ht))
            grad = torch.autograd.grad(out, self.x, self.dy) if self.train else ()
            return tuple(t.detach() for t in (*out, *grad))

    def __enter__(self):
        require(self.base is None, "Already captured")
        api, pc = _frontend()
        _driver()
        choose = pc.choose_pieces
        alloc = api.make_execution_resources
        records = []

        def override(**kw):
            pieces, unit = choose(**kw)
            require(
                kw["num_seqs"] == 1 and kw["heads_out"] == self.heads, "Unexpected batch or heads"
            )
            return self.cap or pieces, unit

        def capture_alloc(graph, *args, **kw):
            resources = alloc(graph, *args, **kw)
            require(
                type(graph.selected_engine).__name__ == "GdnFrostEngine", "Expected GdnFrostEngine"
            )
            engine = graph._compiled_plans[graph._plan_index].compiled
            records.append(
                _layout(
                    resources[0], engine, self.heads, self.pieces, C.is_current_stream_capturing()
                )
            )
            return resources

        with (
            _LOCK,
            _override(api, fprop_cache={}, bprop_cache={}),
            _override(pc, choose_pieces=override),
        ):
            self._run(api)
            C.synchronize()
            with _override(api, make_execution_resources=capture_alloc):
                self._run(api)
                C.synchronize()
                require(
                    len(records) == 1 + int(self.train),
                    "Expected forward and optional backward workspace",
                )
                for info in records:
                    require(
                        info["cuts"][: self.n + 1].tolist() == self.cuts,
                        "Sequence boundaries differ from plan",
                    )
                records.clear()
                self.base = C.CUDAGraph(keep_graph=True)
                with C.graph(self.base, stream=self.stream):
                    self.outputs = self._run(api)
                self.base.instantiate()
                self.base.replay()
                C.synchronize()
            self.keep_plans = (api.fprop_cache, api.bprop_cache)
        require(len(records) == 1 + int(self.train), "Unexpected captured workspaces")
        for i, loc in enumerate(records):
            for rev in range(i + 1):
                seed = self.dy[-1] if rev else self.x[-1]
                addresses = (
                    loc["state_m"],
                    loc["state_g" if rev else "state_h"],
                    loc["state_dx_end" if rev else "state_x"],
                )
                require(len(set(addresses)) == 3, "In-place FROST transition unsupported")
                self.jobs.append((*addresses, seed.data_ptr(), self.n, self.heads, bool(rev)))
        self.ops["orig"] = self.base.replay
        return self

    def bind(self, tags):
        require(
            self.base is not None and not self.executables, "Bind one set of plans per experiment"
        )
        plans = {tag: Plan.parse(tag) for tag in tags if tag != "orig"}
        if not plans:
            return
        require(self.stream == C.current_stream(), "Capture stream changed")
        size = max(p.scratch_bytes(self.n, self.heads, self.train) for p in plans.values())
        self.pool = torch.empty(size, dtype=torch.uint8, device=self.x[0].device)
        lib = _driver()
        for tag, plan in plans.items():
            _cuda.prepare(self.device, plan)
            paths = []
            for job in self.jobs:
                child = C.CUDAGraph(keep_graph=True)
                with C.graph(child, stream=self.stream):
                    _cuda.launch(self.device, plan, *job, self.pool, self.stream.cuda_stream)
                paths.append(child)
            self.children.extend(paths)
            ptr = ct.c_void_p()
            graphs = (ct.c_void_p * len(paths))(*(ch.raw_cuda_graph() for ch in paths))
            _call(lib.substitute, self.base.raw_cuda_graph(), len(paths), graphs, ct.byref(ptr))
            self.executables.append(ptr)
            self.ops[tag] = partial(_call, lib.play, ptr, self.stream.cuda_stream)

    def __exit__(self, *exc):
        C.synchronize()
        for handle in self.executables:
            _call(_driver().release, handle)
        self.executables.clear()
        self.children.clear()
        self.ops.clear()
        self.base.reset()
        self.base = self.keep_plans = self.pool = self.outputs = None
        self.jobs.clear()
