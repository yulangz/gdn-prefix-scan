"""Fixed-input, randomized CUDA-event comparisons. Run on an allocated SM103 GPU only."""

import argparse
from contextlib import ExitStack
import gc
import json
import math
import random
from statistics import median

import torch

from .gdn import sample
from .plans import choices, cuts, frozen, segments, ceil
from .frost import Experiment

C = torch.cuda
NAMES = ("O", "HT", "dQ", "dK", "dV", "dG", "dBeta", "dH0")
DEFAULT_METHODS = (
    "orig",
    "fp32.S0",
    "fp32.S",
    "fp32.T",
    "fp32.SatT",
    "bf3.T",
    "bf3.H",
    "bf9.T",
    "bf9.H",
)


def inputs(h, k, train, seed):
    x = sample(
        k * 1024,
        2,
        h,
        128,
        seed=seed,
        device="cuda",
        dtype=torch.float32,
        grad=train,
        model_dtypes=True,
    )
    if not train:
        return x, None
    gen = torch.Generator(device="cuda").manual_seed(seed + 413)
    return x, tuple(
        torch.randn(t.shape, dtype=t.dtype, device=t.device, generator=gen) for t in (x[2], x[-1])
    )


def measure(ops, repetitions, seed, warmup):
    rng = random.Random(seed)
    pairs = {label: (C.Event(enable_timing=True), C.Event(enable_timing=True)) for label in ops}
    times = {name: [] for name in ops}
    C.synchronize()
    for _ in range(warmup):
        for op in ops.values():
            op()
    C.synchronize()
    for _ in range(repetitions):
        for name in rng.sample(list(ops), len(ops)):
            start, end = pairs[name]
            start.record()
            ops[name]()
            end.record()
        C.synchronize()
        for name, (start, end) in pairs.items():
            times[name].append(start.elapsed_time(end) * 1000)
    return times


def errors(actual, reference):
    result = {}
    for name, a, b in zip(NAMES[: len(actual)], actual, reference, strict=True):
        if a.shape != b.shape:
            raise ValueError(f"Shape mismatch in {name}")
        # Bound temporary memory even for long sequences.
        sums = torch.zeros(2, device=a.device, dtype=torch.float64)
        for x, y in zip(a.reshape(-1).split(2**21), b.reshape(-1).split(2**21), strict=True):
            y = y.float()
            sums += torch.stack(((x.float() - y).square().sum(), y.square().sum()))
        num, den = sums.tolist()
        if not math.isfinite(num + den):
            raise ValueError("Nonfinite tensor: " + name)
        result[name] = math.sqrt(num / max(1e-30, den))
    return result


def _group(menu):
    unique = {}
    aliases = {}
    for label, (cap, tag) in menu.items():
        aliases[label] = unique.setdefault(cap, {}).setdefault(tag, label)
    return unique, aliases


def _joint(x, dy, menu, reps, seed, warmup, validate=False):
    groups, aliases = _group(menu)
    ops = {}
    by_cap = {}
    diagnostics = {}
    with ExitStack() as stack:
        order = list(groups)
        random.Random(seed).shuffle(order)
        for cap in order:
            graph = stack.enter_context(Experiment(x, dy, cap))
            graph.bind(groups[cap])
            by_cap[cap] = graph
            for tag, label in groups[cap].items():
                ops[label] = graph.ops[tag]
        times = measure(ops, reps, seed, warmup)
        if validate:
            ops["orig"]()
            ref = [t.clone() for t in by_cap[0].outputs]
            for name, (cap, tag) in menu.items():
                op = by_cap[cap]
                op.ops[tag]()
                diagnostics[name] = errors(op.outputs, ref)
    return {name: times[alias] for name, alias in aliases.items()}, diagnostics


def protocol(h, k, task):
    """Measurement budget from the fixed v2 study."""
    seed = 131 + h * 177 + k * 311 + int(task == "FB") * 117
    initial, confirm = (5, 9) if k * h >= 1024 else (9, 15)
    hold = 41 if k == 128 else 15 if k * h >= 4096 else 23 if k * h >= 1024 else 31
    return seed, initial, confirm, hold


def tune(h, k, task, input_seed, trace=None):
    """7 cuts x 11 families x 6 schedules, confirm 77, freeze before testing."""
    seed, initial, confirm, _ = protocol(h, k, task)
    x, dy = inputs(h, k, task == "FB", input_seed)
    caps = cuts(h, k)
    random.Random(seed).shuffle(caps)
    finalists = {}
    if trace is not None:
        trace.update(seed=input_seed, first_rounds=initial, confirm_rounds=confirm, candidates=[])
    for cap in caps:
        grid = choices(segments(h, k, cap), h)
        with Experiment(x, dy, cap) as exp:
            exp.bind(tag for tags in grid.values() for tag in tags)
            raw = measure(exp.ops, initial, seed + cap, 3)
            for family, tags in grid.items():
                winner = min(tags, key=lambda tag: median(raw[tag]))
                finalists[family, cap] = (cap, winner)
                if trace is not None:
                    trace["candidates"].extend(
                        dict(
                            family=family,
                            cap=cap,
                            tag=tag,
                            initial_us=median(raw[tag]),
                            finalist=(tag == winner),
                        )
                        for tag in tags
                    )
    confirm_times, _ = _joint(x, dy, finalists, confirm, seed + 913, 2)
    chosen = {}
    for family in grid:
        best = min(caps, key=lambda cap: median(confirm_times[family, cap]))
        chosen[family] = finalists[family, best]
    chosen["fp32.SatT"] = finalists["fp32.S", chosen["fp32.T"][0]]
    chosen["fp32.TatS"] = finalists["fp32.T", chosen["fp32.S"][0]]
    for family in grid:
        chosen[family + "0"] = finalists[family, 0]
    chosen["orig"] = (0, "orig")
    if trace is not None:
        for r in trace["candidates"]:
            if r["finalist"]:
                r["confirmed_us"] = median(confirm_times[r["family"], r["cap"]])
                r["chosen"] = (r["cap"], r["tag"]) == chosen[r["family"]]
    return chosen


def _wrap(op, x, dy):
    def call():
        y = op(*x)
        grad = () if dy is None else torch.autograd.grad(y, x, dy)
        return tuple(t.detach() for t in (*y, *grad))

    return call


def public_bench(x, dy, menu, reps, seed):
    """Measure public API end to end, separately from the historical experiment."""
    from .frontend import baseline, piecewise
    import functools

    groups, aliases = _group(menu)
    ops = {}
    outputs = {}
    for cap, configs in groups.items():
        pieces = cap or min(148 // x[2].shape[1], max(16, len(x[0]) // 1024))
        span = 64 * ceil(len(x[0]) // 64, pieces)
        for tag, label in configs.items():
            op = baseline if tag == "orig" else functools.partial(piecewise, plan=tag, span=span)
            run = _wrap(op, x, dy)
            for _ in range(3):
                run()
            capture = C.CUDAGraph()
            with C.graph(capture, stream=C.current_stream()):
                outputs[label] = run()
            ops[label] = capture.replay
    raw = measure(ops, reps, seed, 4)
    diagnostics = {name: errors(outputs[alias], outputs["orig"]) for name, alias in aliases.items()}
    return {n: raw[a] for n, a in aliases.items()}, diagnostics


def _main(args):
    h, k, task = args.heads, args.k, args.task
    seed, _, _, rounds = protocol(h, k, task)
    reps = args.reps or rounds
    trace = {} if args.retune else None
    if args.retune:
        if args.engine != "graph":
            raise ValueError("The historical tuning budget is defined only for graph mode")
        menu = tune(h, k, task, args.seed + 88091, trace)
        gc.collect()
        C.empty_cache()
    else:
        menu = frozen(h, k, task)
    labels = list(dict.fromkeys(["orig", *args.methods.split(",")]))
    menu = {m: menu[m] for m in labels}
    x, dy = inputs(h, k, task == "FB", args.seed)
    if args.engine == "graph":
        raw, diagnostics = _joint(x, dy, menu, reps, seed + 1371, 4, True)
    else:
        raw, diagnostics = public_bench(x, dy, menu, reps, seed + 1371)
    results = {}
    for label, values in raw.items():
        cap, tag = menu[label]
        us = median(values)
        ratio = median(raw["orig"]) / us
        row = {
            "tag": tag,
            "cap": cap,
            "us": us,
            "native_over": ratio,
            "relative_l2_vs_native": diagnostics[label],
            "samples_us": values,
        }
        if label != "orig" or args.engine == "graph":
            row["pieces"] = segments(h, k, cap)
        results[label] = row
        print(
            f"{label:14} {us:10.3f} us  {ratio:6.3f}x  max rel L2 {max(diagnostics[label].values()):.4g}"
        )
    if "bf3.H" in raw and "fp32.S" in raw:
        print("FP32 serial / mixed3", round(median(raw["fp32.S"]) / median(raw["bf3.H"]), 4))
    if args.json:
        import cudnn

        record = dict(
            inputs="synthetic",
            calibration=trace,
            replay_seed=seed + 1371,
            warmup=4,
            rounds=reps,
            task=task,
            engine=args.engine,
            heads=h,
            k=k,
            seed=args.seed,
            selection="retuned" if args.retune else "archived",
            torch=torch.__version__,
            cuda=torch.version.cuda,
            frontend=cudnn.__version__,
            sm=C.get_device_capability(),
            sm_count=C.get_device_properties(C.current_device()).multi_processor_count,
            backend=cudnn.backend_version_string(),
            results=results,
        )
        with open(args.json, "x", encoding="utf-8") as f:
            json.dump(record, f, allow_nan=False, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=["public", "graph"], default="public")
    parser.add_argument("--heads", type=int, choices=[2, 4, 8], default=2)
    parser.add_argument("--k", type=int, choices=[8, 16, 32, 64, 128, 256, 512, 1024], default=8)
    parser.add_argument("--task", choices=["F", "FB"], default="F")
    parser.add_argument("--retune", action="store_true")
    parser.add_argument("--methods", default=",".join(DEFAULT_METHODS))
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--reps", type=int)
    parser.add_argument("--json", help="New output path; refuses to overwrite an existing file")
    args = parser.parse_args()
    if args.reps is not None and args.reps < 1:
        parser.error("--reps must be positive")
    if args.retune and args.engine != "graph":
        parser.error("Use --engine graph to retune")
    valid = frozen(args.heads, args.k, args.task)
    if any(label not in valid for label in args.methods.split(",")):
        parser.error("Unknown method. Available: " + ",".join(valid))
    if not C.is_available() or C.get_device_capability() != (10, 3):
        parser.error("Requires an allocated SM103 GPU")
    print("Synthetic inputs;", args.engine, args.task, "2/" + str(args.heads), f"{args.k}K")
    with C.stream(C.Stream()):
        _main(args)


if __name__ == "__main__":
    main()
