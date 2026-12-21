"""Offline check of the external Frontend checkout and its CPython extension.

No import of cuDNN, no extraction, no edits, and no driver initialization.
"""

import argparse
import hashlib
from pathlib import Path
import tarfile

COMMIT = "c77075bc5e7b239fedf8848aa263c5cb738beab4"
ARCHIVE = "69e90128881e754687db2f4823f7b0e3719f03a086183ec8d59a8a6c6e69aa32"
BINARY = "5a5207890d6de0f176d0580eb824e7381f5688b61bceaecf8c9a42fa1c937a5c"
EXTENSION = "_compiled_module.cpython-312-x86_64-linux-gnu.so"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(archive, source):
    if digest(archive) != ARCHIVE:
        raise ValueError("Unexpected Frontend archive digest")
    pkg = source / "python/cudnn"
    prefix = f"cudnn-frontend-{COMMIT}/python/cudnn/"
    known = set()
    with tarfile.open(archive, "r:gz") as upstream:
        for entry in upstream:
            if not entry.isfile() or not entry.name.startswith(prefix):
                continue
            name = entry.name[len(prefix) :]
            with upstream.extractfile(entry) as ref:
                if (pkg / name).read_bytes() != ref.read():
                    raise ValueError("Changed file " + name)
            known.add(name)
    if not known:
        raise ValueError("Missing upstream package")
    if digest(pkg / EXTENSION) != BINARY:
        raise ValueError("Unexpected Frontend CPython 3.12 extension")
    extras = [
        str(path.relative_to(pkg))
        for path in pkg.rglob("*")
        if path.is_file()
        and path.suffix in {".py", ".so", ".pyi", ".pyd"}
        and path.relative_to(pkg).as_posix() not in known | {EXTENSION}
    ]
    if extras:
        raise ValueError("Unexpected importable files: " + str(extras[:3]))
    print(f"Matched {len(known)} files under python/cudnn and the CPython 3.12 extension")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("source", type=Path)
    args = cli.parse_args()
    verify(args.archive, args.source)
