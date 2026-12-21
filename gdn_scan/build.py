"""Ahead-of-time build. Neither a GPU nor an installed driver is needed."""

import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

SOURCES = Path(__file__).parent / "kernels"
VARIANTS = {"f0": ("quad_float.cu", 0)}
for _kind, _file in [("w", "quad_warp.cu"), ("t", "quad_tmem.cu")]:
    for _precision in (1, 3, 9):
        VARIANTS[_kind + str(_precision)] = (_file, _precision)


def destination():
    return Path(
        os.environ.get("GDN_SCAN_LIB", Path.home() / ".cache/gdn_scan/0.1/sm_103a")
    ).expanduser()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=destination())
    parser.add_argument("--nvcc", default=os.getenv("NVCC", "nvcc"))
    parser.add_argument(
        "--with-frost", action="store_true", help="Build the optional CUDA Driver graph adapter"
    )
    parser.add_argument("--fp32-only", action="store_true")
    args = parser.parse_args()
    nvcc = shutil.which(args.nvcc)
    if not nvcc:
        parser.error("CUDA 13 toolkit missing. Set NVCC or pass --nvcc.")
    out = args.output.resolve()
    out.mkdir(exist_ok=True, parents=True)
    flags = [
        "-gencode",
        "arch=compute_103a,code=sm_103a",
        "-DQUAD_V2",
        "-std=c++17",
        "-O3",
        "--shared",
        "-Xcompiler=-fPIC",
        "-lineinfo",
    ]
    for libdir in ("lib64", "lib"):
        lib = Path(nvcc).resolve().parents[1] / libdir
        if (lib / "libcudart_static.a").exists():
            flags.append("-L" + str(lib))
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        for name, (file, prec) in VARIANTS.items():
            if args.fp32_only and prec:
                continue
            print("Compiling", name, flush=True)
            subprocess.run(
                [nvcc, *flags, "-DPREC=" + str(prec), file, "-o", Path(tmp) / (name + ".so")],
                cwd=SOURCES,
                check=True,
            )
        if args.with_frost:
            # Driver symbols are resolved from libcuda by the Python adapter.
            inc = Path(nvcc).resolve().parents[1] / "include"
            subprocess.run(
                [
                    os.environ.get("CXX", "c++"),
                    "-I" + str(inc),
                    "-shared",
                    "-fPIC",
                    "-std=c++17",
                    "-O2",
                    "graph.cc",
                    "-o",
                    Path(tmp) / "graph.so",
                ],
                cwd=SOURCES,
                check=True,
            )
        for artifact in Path(tmp).glob("*.so"):
            os.replace(artifact, out / artifact.name)
    print("Built", out)


if __name__ == "__main__":
    main()
