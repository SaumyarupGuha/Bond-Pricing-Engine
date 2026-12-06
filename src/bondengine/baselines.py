"""Reference implementations used to VERIFY and BENCHMARK the Numba kernels.

* ``py_*``  - plain-Python scalar code performing the SAME floating-point
  operations in the SAME order as the kernels.  The test suite asserts the
  compiled batch output equals this reference (invariant I11), so the fast
  path cannot silently drift from the readable one.
* ``numpy_batch_dirty`` - the idiomatic vectorised NumPy approach, the
  "obvious" alternative the benchmark compares against.
"""

from __future__ import annotations

import math

import numpy as np


def py_dirty_from_yield(t, cf, f: float, y: float) -> float:
    x = y / f
    if not x > -1.0:
        return math.nan
    log_base = math.log1p(x)
    total = 0.0
    for k in range(len(t)):
        total += cf[k] * math.exp(-t[k] * log_base)
    return total


def py_batch_dirty(offsets, t, cf, freq, y) -> list[float]:
    m = int(offsets[-1])  # only the cash flows these bonds own
    t_l, cf_l, off = t[:m].tolist(), cf[:m].tolist(), offsets.tolist()
    out = []
    for b in range(len(off) - 1):
        a, e = off[b], off[b + 1]
        out.append(py_dirty_from_yield(t_l[a:e], cf_l[a:e], float(freq[b]), float(y[b])))
    return out


def numpy_batch_dirty(offsets, t, cf, freq, y) -> np.ndarray:
    counts = np.diff(offsets)
    log_base = np.repeat(np.log1p(y / freq), counts)
    pv = cf * np.exp(-t * log_base)
    return np.add.reduceat(pv, offsets[:-1])
