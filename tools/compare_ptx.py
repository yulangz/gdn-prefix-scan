"""Optional CPU-only check of retained device entries against an authorized source snapshot."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gdn_scan.build import SOURCES, VARIANTS  # noqa: E402


def entries(s):
    """Normalize whitespace and the compiler-assigned per-entry block label prefix."""
    result = {}
    for key, body in re.findall(r"^\.visible \.entry (\w+)(.*?^\})", s, re.M | re.S):
        if key in result:
            raise ValueError("Duplicate PTX entry: " + key)
        ids = set(re.findall(r"\$L__BB(\d+)_", body))
        if len(ids) > 1:
            raise ValueError("Ambiguous label prefix: " + key)
        result[key] = " ".join(re.sub(r"\$L__BB\d+_", "$L__BB_", body).split())
    if not result:
        raise ValueError("Missing visible PTX entries")
    return result


def compare(original, candidate):
    a, b = entries(original), entries(candidate)
    different = [k for k, v in b.items() if a.get(k) != v]
    if different:
        raise ValueError(f"Different or missing PTX entries: {different[:3]}")
    return len(b)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path, help="Authorized snapshot of the original CUDA sources")
    cli.add_argument("--nvcc", default="nvcc")
    args = cli.parse_args()
    with (ROOT / "docs/origins.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            src = args.source / row["source"]
            if (
                src.suffix in (".cu", ".cuh")
                and sha256(src.read_bytes()).hexdigest() != row["source_sha256"]
            ):
                raise ValueError("Source hash mismatch: " + src.name)
    total = 0
    with tempfile.TemporaryDirectory() as tmp:
        for label, (file, prec) in VARIANTS.items():
            texts = []
            for d in (args.source, SOURCES):
                dest = Path(tmp) / "entry.ptx"
                subprocess.run(
                    [
                        args.nvcc,
                        "-arch=sm_103a",
                        "-O3",
                        "-std=c++17",
                        "-DQUAD_V2",
                        "-DPREC=" + str(prec),
                        "-ptx",
                        file,
                        "-o",
                        str(dest),
                    ],
                    cwd=d,
                    check=True,
                )
                texts.append(dest.read_text(encoding="utf-8"))
            n = compare(*texts)
            print(label, n, "matched", flush=True)
            total += n
    print("Matched", total, "retained device entries")


if __name__ == "__main__":
    main()
