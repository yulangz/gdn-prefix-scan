"""Control flow and synthetic calibration checks only. No CUDA calls."""

import os
from pathlib import Path

import pytest
import torch

from gdn_scan import benchmark as bench
from gdn_scan.check import verify_scan, verify_gdn
from gdn_scan.frost import _BINARY, verify_source
from gdn_scan.plans import cuts, choices, segments, frozen
from tools.verify_frontend import BINARY, verify


def test_aliases_and_metrics():
    unique, aliases = bench._group({"A": (0, "M"), "B": (0, "M"), "C": (5, "M")})
    assert unique == {0: {"M": "A"}, 5: {"M": "C"}}
    assert aliases["B"] == "A"
    x = torch.ones(4, 3)
    assert bench.errors([x, 2 * x], [x, x]) == {"O": 0.0, "HT": 1.0}
    with pytest.raises(ValueError, match="Nonfinite"):
        bench.errors([x * float("nan")], [x])


@pytest.mark.parametrize("h,k,task", [(2, 8, "F"), (4, 128, "FB"), (8, 1024, "FB")])
def test_tune(monkeypatch, h, k, task):
    history = []

    class Exp:
        def __init__(self, x, dy, cap):
            self.cap = cap
            self.ops = {"orig": (cap, "orig")}

        def __enter__(self):
            return self

        def bind(self, tags):
            for t in tags:
                self.ops[t] = (self.cap, t)

        def __exit__(self, *exc):
            self.ops.clear()

    def fake(ops, repetitions, seed, warmup):
        history.append((len(ops), repetitions, warmup))
        return {label: [float(c + 1)] for label, (c, t) in ops.items()}

    monkeypatch.setattr(bench, "Experiment", Exp)
    monkeypatch.setattr(bench, "inputs", lambda *a: (None, None))
    monkeypatch.setattr(bench, "measure", fake)
    trace = {}
    cfg = bench.tune(h, k, task, 0, trace)
    assert len(trace["candidates"]) == 462
    assert sum(r.get("chosen", False) for r in trace["candidates"]) == 11
    assert sum(r["finalist"] for r in trace["candidates"]) == 77
    assert set(cfg) == set(frozen(h, k, task))
    assert cfg["fp32.SatT"][0] == cfg["fp32.T"][0]
    for key, tags in choices(segments(h, k, 0), h).items():
        assert cfg[key] == cfg[key + "0"] == (0, tags[0])
    seed, initial, confirm, hold = bench.protocol(h, k, task)
    assert history[:-1] == [(67, initial, 3)] * len(cuts(h, k))
    assert history[-1] == (77, confirm, 2)
    assert hold == {8: 31, 128: 41, 1024: 15}[k]


def test_upstream_guard(tmp_path):
    assert BINARY == _BINARY
    fake = tmp_path / "foo.tgz"
    fake.write_bytes(b"not an archive")
    with pytest.raises(ValueError, match="digest"):
        verify(fake, tmp_path)
    with pytest.raises(FileNotFoundError):
        verify_source(Path(tmp_path))


def test_entry_points():
    verify_gdn()
    verify_scan(False, ("serial", "tree"))
    with pytest.raises(ValueError):
        verify_scan(False, rounds=1)


@pytest.mark.gpu
@pytest.mark.skipif(os.environ.get("GDN_RUN_GPU") != "1", reason="Explicit GPU opt-in required")
def test_hardware():
    verify_scan(cuda=True)
