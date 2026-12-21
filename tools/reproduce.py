"""Recompute the study's comparisons from aggregate data, without CUDA or PyTorch."""

import argparse
from collections import defaultdict
from pathlib import Path
from hashlib import sha256
import csv
import math
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gdn_scan.plans import Plan, choices, cuts, segments, frozen  # noqa: E402


def read(name):
    with (ROOT / "results" / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def key(row):
    return (int(row["h"]), int(row["k"]), row["task"])


def require(condition, what):
    if not condition:
        raise ValueError(f"Failed audit: {what}")


def get_results():
    for m in read("sources.csv"):
        file = ROOT / "results" / Path(m["source"]).name
        require(sha256(file.read_bytes()).hexdigest() == m["extract_sha256"], file.name)
        require(len(read(file.name)) == int(m["rows"]), file.name)
    grid = defaultdict(list)
    results = defaultdict(dict)
    for r in read("detail.csv"):
        pt = key(r)
        h, k, _ = pt
        name = r["method"]
        require(name not in results[pt], (pt, name))
        results[pt][name] = r
        n, span, tail = map(int, (r["segments"], r["span"], r["tail"]))
        require((n - 1) * span + tail == 1024 * k and 0 < tail <= span and span % 64 == 0, pt)
        require(segments(h, k, int(r["cap"])) == n, pt)
        for total, parts in [
            ("edge_us", "rise_us root_us scatter_us pack_us"),
            ("gpu_us", "edge_us summary_us prefill_us recompute_us rest_us"),
        ]:
            require(
                math.isclose(
                    float(r[total]), sum(float(r[a]) for a in parts.split()), abs_tol=2e-5
                ),
                pt,
            )
    for r in read("cal.csv"):
        grid[key(r), r["family"], int(r["cap"])].append(r)
    winners = defaultdict(list)
    for (pt, family, cap), rows in grid.items():
        h, k, task = pt
        n = segments(h, k, cap)
        expected = choices(n, h)[family]
        require(
            len(rows) == 6 and sorted(r["tag"] for r in rows) == sorted(expected), (pt, cap, family)
        )
        for tag in expected:
            Plan.parse(tag).scratch_bytes(n, h, task == "FB")
        finalists = [r for r in rows if r["finalist"] == "True"]
        require(
            len(finalists) == 1
            and float(finalists[0]["initial"]) == min(float(r["initial"]) for r in rows),
            pt,
        )
        winners[pt, family].append(finalists[0])
    require(len(results) == 48 and len(winners) == 48 * 11, "shape/family count")
    for (pt, family), rows in winners.items():
        h, k, _ = pt
        default = min(148 // h, max(k, 16))
        require(sorted(int(r["cap"]) for r in rows) == sorted(c or default for c in cuts(h, k)), pt)
        chosen = [r for r in rows if r["chosen"] == "True"]
        require(
            len(chosen) == 1
            and float(chosen[0]["confirmed"]) == min(float(r["confirmed"]) for r in rows),
            pt,
        )
        held = results[pt][family]
        require(
            all(chosen[0][field] == held[field] for field in ["tag", "cap", "span"]), (pt, family)
        )
    errors = defaultdict(dict)
    for r in read("accuracy.csv"):
        pt = key(r)
        require(r["n"] == results[pt][r["method"]]["segments"], pt)
        require(math.isfinite(float(r["rel"])), pt)
        errors[pt, r["method"], r["reference"]][r["tensor"]] = float(r["rel"])
    summary = []
    for pt, a in sorted(results.items()):
        h, k, task = pt
        plans = frozen(*pt)
        require(plans.keys() == a.keys(), pt)
        for method, raw in a.items():
            cap, tag = plans[method]
            require(
                tag == raw["tag"] and cap == (0 if raw["official"] == "True" else int(raw["cap"])),
                pt,
            )
            if method != "orig":
                Plan.parse(tag).levels(int(raw["segments"]))
            for ref in ["stock", "fp64"]:
                e = errors[pt, method, ref]
                require(
                    set(e)
                    == (
                        {"O", "HT"}
                        if task == "F"
                        else {"O", "HT", "dQ", "dK", "dV", "dG", "dBeta", "dH0"}
                    ),
                    (pt, method, ref),
                )
        require(all(v == 0 for v in errors[pt, "fp32.S0", "stock"].values()), pt)
        for probe, family, source in (
            ("fp32.SatT", "fp32.S", "fp32.T"),
            ("fp32.TatS", "fp32.T", "fp32.S"),
        ):
            require(a[probe]["span"] == a[source]["span"], pt)
            same_cut = [r for r in winners[pt, family] if r["cap"] == a[source]["cap"]]
            require(len(same_cut) == 1 and a[probe]["tag"] == same_cut[0]["tag"], (pt, probe))
        for method in a:
            if method.endswith("0"):
                match = [r for r in winners[pt, method[:-1]] if r["cap"] == a["orig"]["cap"]]
                require(
                    len(match) == 1
                    and a[method]["tag"] == match[0]["tag"]
                    and a[method]["span"] == a["orig"]["span"],
                    (pt, method),
                )

        mixed = min(
            ("bf3.H", "bf9.H", "tf32.H"),
            key=lambda m: min(float(r["confirmed"]) for r in winners[pt, m]),
        )
        if k <= 256:
            require(mixed == "bf3.H", pt)

        def ms(label):
            return float(a[label]["ms"])

        summary.append(
            dict(
                qk=2,
                v=h,
                k=k,
                task=task,
                native_us=1000 * ms("orig"),
                serial_us=1000 * ms("fp32.S"),
                tree_us=1000 * ms("fp32.T"),
                mixed3_us=1000 * ms("bf3.H"),
                native_over_tree=ms("orig") / ms("fp32.T"),
                native_over_mixed3=ms("orig") / ms("bf3.H"),
                serial_same_cut_over_tree=ms("fp32.SatT") / ms("fp32.T"),
                serial_over_mixed3=ms("fp32.S") / ms("bf3.H"),
                mixed3_time_reduction_pct=100 * (1 - ms("bf3.H") / ms("orig")),
                calibrated_mixed_family=mixed,
                tree_output_rel_fp64=errors[pt, "fp32.T", "fp64"]["O"],
            )
        )
    return summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--csv", type=Path)
    args = cli.parse_args()
    rows = get_results()
    if args.csv:
        with args.csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    for r in rows:
        if (r["v"], r["k"], r["task"]) == (2, 64, "F"):
            print("2/2 64K F, archived medians (us)")
            for key in ("native_us", "serial_us", "tree_us", "mixed3_us"):
                print(key, round(r[key], 3))
            for key in ("native_over_mixed3", "serial_over_mixed3", "serial_same_cut_over_tree"):
                print(key, round(r[key], 3))
    print("Verified", len(rows), "shape/task points, including the 11-family calibration grid.")


if __name__ == "__main__":
    main()
