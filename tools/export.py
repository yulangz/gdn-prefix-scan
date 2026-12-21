"""Optional extraction from an authorized export of the three original v2 tables."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path

KEY = ["h", "k", "task"]
METHODS = {"orig", "fp32.SatT", "fp32.TatS"}
for prec in ("fp32", "tf32", "bf3", "bf9"):
    for role in ("S", "T") if prec == "fp32" else ("S", "T", "H"):
        METHODS.update((prec + "." + role, prec + "." + role + "0"))


def write(dst, rows):
    with dst.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def export(source, out):
    out.mkdir(exist_ok=True, parents=True)
    manifest = []
    for name, cols in [
        (
            "detail",
            "method alias cap official segments span tail tag ms n edge_us gpu_us summary_us prefill_us recompute_us rest_us rise_us root_us scatter_us pack_us mm span_bound tmp_MiB",
        ),
        ("cal", "family cap n span tag initial finalist confirmed chosen"),
        ("accuracy", "method n reference tensor rel"),
    ]:
        src = source / (name + ".csv")
        rows = []
        with src.open(encoding="utf-8") as f:
            for number, r in enumerate(csv.DictReader(f), 2):
                if r["mode"] != ("oracle" if name == "accuracy" else "hold"):
                    continue
                if name != "cal" and r["method"] not in METHODS:
                    continue
                if name == "accuracy" and r["reference"] not in ("stock", "fp64"):
                    continue
                rows.append(dict(record=number, **{k: r[k] for k in KEY + cols.split()}))
        dst = out / src.name
        write(dst, rows)
        manifest.append(
            {
                "source": "tables/quad/v2/" + src.name,
                "sha256": sha256(src.read_bytes()).hexdigest(),
                "rows": len(rows),
                "extract_sha256": sha256(dst.read_bytes()).hexdigest(),
            }
        )
        if name == "detail":
            plans = [
                {
                    **{k: r[k] for k in KEY + ["method", "tag"]},
                    "cap": 0 if r["official"] == "True" else int(r["cap"]),
                }
                for r in rows
            ]
            write(out / "frozen.csv", plans)
    write(out / "sources.csv", manifest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    export(args.source, args.out)
