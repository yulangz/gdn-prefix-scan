"""Fixed schedules and the v2 calibration grid. No CUDA or data files at import."""

from dataclasses import dataclass
import csv
from pathlib import Path

FP_ROWS = (1, 2, 4, 8, 16, 32)
PACKED = (402, 404, 408)
P = {"fp32": 0, "tf32": 1, "bf3": 3, "bf9": 9}
PRESETS = {
    "serial": "0.2.0.0.0.0",
    "tree": "0.2.32.16.4.1",
    "tf32": "1.404.264.232.4.1",
    "bf16x3": "3.404.264.232.4.1",
    "bf16x9": "9.404.232.232.4.1",
    "mixed": "3.2.264.232.4.1",
    "mixed9": "9.2.232.232.4.1",
}


@dataclass(frozen=True)
class Plan:
    precision: int
    root: int
    up: int = 0
    down: int = 0
    radix: int = 0
    depth: int = 0

    @classmethod
    def parse(cls, value):
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise ValueError("Pass a Plan, preset or six-integer schedule")
        fields = PRESETS.get(value, value).split(".")
        if len(fields) != 6:
            raise ValueError(f"Unknown schedule {value!r}. Presets: {list(PRESETS)}")
        return cls(*map(int, fields))

    def __post_init__(self):
        if any(type(v) is not int for v in vars(self).values()):
            raise ValueError("Non-integer schedule")
        if self.precision not in P.values() or self.depth not in (0, 1, 2):
            raise ValueError("Unknown precision or depth")
        rows = (
            FP_ROWS
            if self.precision == 0
            else (104, 108, 116, 216, 232, 332) + (() if self.precision == 9 else (264,))
        )
        allowed = rows if not self.precision else rows + PACKED + (FP_ROWS if self.depth else ())
        if self.root not in allowed:
            raise ValueError("Unsupported root panel")
        if self.depth == 0:
            if any((self.up, self.down, self.radix)):
                raise ValueError("Serial plans have no sweeps")
        elif self.radix < 2 or self.up not in rows or self.down not in rows:
            raise ValueError("Unsupported sweep panel or radix")

    @property
    def tag(self):
        return ".".join(
            str(x) for x in (self.precision, self.root, self.up, self.down, self.radix, self.depth)
        )

    def levels(self, n):
        if n < 1 or self.radix**self.depth >= n and self.depth:
            raise ValueError("A tree needs more segments than radix ** depth")
        levels = [n]
        for _ in range(self.depth):
            levels.append(ceil(levels[-1], self.radix))
        return levels

    def scratch_bytes(self, n, heads, reverse=False):
        """Additional workspace only. Every child has one last, unused outgoing map."""
        if heads < 1 or n * heads * (24576 if self.precision == 9 else 16384) >= (1 << 31):
            raise ValueError("Dimensions exceed CUDA kernel indexing limits")
        sizes = self.levels(n)
        matrices = n if reverse and not self.precision else 0
        matrices += sum(3 * m - 2 for m in sizes[1:])
        pack = sizes[-1] * (98304 if self.precision == 9 else 65536) if self.root in PACKED else 0
        return heads * (matrices * 65536 + pack)


def frozen(h, k, task):
    """Read only the preselected configurations, never choose by test time."""
    with Path(__file__).with_name("frozen.csv").open(encoding="utf-8") as file:
        rows = {
            r["method"]: (int(r["cap"]), r["tag"])
            for r in csv.DictReader(file)
            if (int(r["h"]), int(r["k"]), r["task"]) == (h, k, task)
        }
    if not rows:
        raise ValueError("No archived configurations for this shape")
    return rows


# Adapted from the fixed 148-SM v2 menu in quad_plan.py.
def ceil(x, d):
    return (x + d - 1) // d


def cuts(h, k):
    # 64-token chunks. Same set for all families. Do not double-count caps
    # that round to the same device spans.
    maxp = 148 // h
    p = min(maxp, max(16, k))
    cand = [
        p,
        p // 2,
        p * 3 // 4,
        maxp,
        maxp * 2,
        p * 5 // 4,
        maxp * 3 // 2,
        maxp * 7 // 8,
        8,
        32,
        64,
        16,
        4,
        6,
        10,
        12,
        20,
        24,
        28,
        p * 2,
        maxp * 3,
    ]
    seen = set()
    result = []
    for cap in cand:
        if cap < 3 or cap > 4 * k:
            continue
        jump = ceil(16 * k, cap)
        if jump in seen:
            continue
        seen.add(jump)
        result.append(0 if cap == p else cap)
        if len(result) == 7:
            return result
    raise ValueError((h, k, result))


def segments(h, k, cap):
    return ceil(16 * k, ceil(16 * k, cap or min(148 // h, max(k, 16))))


def code(prec, root, up=0, down=0, rad=0, depth=0):
    return ".".join(map(str, (prec, root, up, down, rad, depth)))


def series(prec, h):
    # 1..32 FP32 rows, 1xx mma.sync, 2xx tcgen05 with 256 producers,
    # 3xx tcgen05 with 128 producers. 4 rows mask half a warp MMA.
    if not prec:
        return [1, 2, 4, 8, 16, 32]
    return [104, 108, 402 if h == 2 else 116, 404, 408, 216]


def choices(n, h):
    assert n >= 3
    fp = 2 if h == 2 else 4 if h == 4 else 8
    d = 2 if n > 9 else 1

    def r(c):
        return min(n - 1, max(2, c))

    # Waves for the up sweep depend on 2 * (parents-1) * H * 128/rows.
    def wave(rows):
        return r(ceil(n, 1 + 148 // (2 * h * (128 // rows))))

    a = wave(32)
    b = wave(64)
    out = {}
    for nm, prec in P.items():
        out[nm + ".S"] = [code(prec, w) for w in series(prec, h)]
        if not prec:
            tree = [
                (fp, 32, 16, a, 1),
                (fp, 16, 16, a, 1),
                (fp, 32, 32, a, 1),
                (fp, 32, 16, r(a + 1), 1),
                (fp, 32, 32, r(a + 1), 1),
                (fp, 16, 8, 3 if d == 2 else 2, d),
            ]
        else:
            wide = 264 if prec != 9 else 232
            # Explore different sweep widths, roots, depths and radices.
            tree = [
                (108, wide, 232, r(4), 1),
                (216, wide, 232, b, 1),
                (108, 232, 216, a, 1),
                (404, wide, 232, b, 1),
                (216, 232, 232, 3 if d == 2 else 2, d),
                (408, wide, 232, r(b + 1), 1),
            ]
            # A collapsed radix must not shrink a search family.
            tree = list(
                dict.fromkeys(
                    tree
                    + [
                        (232, wide, 216, r(b), 1),
                        (332, 332, 216, r(4), 1),
                        (116, 216, 108, r(2), 1),
                    ]
                )
            )[:6]
            hybrid = [(fp, u, v, j, t) for _, u, v, j, t in tree]
            if len(set(hybrid)) < 6:
                for alt in [
                    (fp, 332, 216, r(2), 1),
                    (fp, 232, 108, r(3), 1),
                    (fp, 216, 216, r(4), 1),
                ]:
                    if len(set(hybrid)) == 6:
                        break
                    ix = next(i for i, z in enumerate(hybrid) if z in hybrid[:i])
                    hybrid[ix] = alt
            out[nm + ".H"] = [code(prec, *q) for q in hybrid]
        out[nm + ".T"] = [code(prec, *q) for q in tree]
    assert len(out) == 11 and all(len(set(v)) == 6 for v in out.values()), (n, h, out)
    for tag in sum(out.values(), []):
        p, w, u, v, r0, d0 = map(int, tag.split("."))
        assert not d0 or r0**d0 < n
    return out
