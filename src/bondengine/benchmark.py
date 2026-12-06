"""Benchmark harness.

Methodology (stated in the report and SUBMISSION.md):
* Throughput uses the compiled CSR store of a synthetic universe, TILED to the
  target size (default 250,000 bonds) so kernels run on realistic, mixed
  maturities.  Each timing is the BEST of several repeats (removes OS noise).
* Pure Python is timed on a sample and expressed per bond (it would take
  minutes on the full set).
* Latency = one bond, one call from Python into the compiled kernel (includes
  the Python->Numba dispatch overhead), percentiles over many calls.
* Determinism: the output of the full batch is hashed for every thread count;
  all hashes must be identical.
"""

from __future__ import annotations

import hashlib
import os
import time

import numba
import numpy as np

from . import baselines, kernels as K
from .compiler import CashFlowStore, gc_paused


def _best(fn, repeats: int = 5) -> float:
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def tile_store(store: CashFlowStore, n_bonds: int) -> dict[str, np.ndarray]:
    if store.size == 0:
        raise ValueError("cannot benchmark an empty store")
    reps = -(-n_bonds // store.size)
    counts = np.tile(np.diff(store.offsets), reps)[:n_bonds]
    offsets = np.zeros(n_bonds + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    m = int(offsets[-1])
    return {
        "offsets": offsets,
        "t": np.tile(store.t, reps)[:m].copy(),
        "cf": np.tile(store.cf, reps)[:m].copy(),
        "freq": np.tile(store.freq, reps)[:n_bonds].copy(),
        "coupon": np.tile(store.coupon_rate, reps)[:n_bonds].copy(),
    }


def _percentiles(samples_ns: list[int]) -> dict[str, float]:
    arr = np.asarray(samples_ns, dtype=np.float64) / 1000.0  # microseconds
    return {
        "p50_us": float(np.percentile(arr, 50)),
        "p99_us": float(np.percentile(arr, 99)),
        "p999_us": float(np.percentile(arr, 99.9)),
        "mean_us": float(arr.mean()),
    }


def run_benchmarks(
    store: CashFlowStore,
    *,
    target_bonds: int = 250_000,
    python_sample: int = 2_000,
    latency_calls: int = 20_000,
    seed: int = 0,
) -> dict:
    K.warmup()
    rng = np.random.default_rng(seed)
    data = tile_store(store, target_bonds)
    off, t, cf, freq = data["offsets"], data["t"], data["cf"], data["freq"]
    n = target_bonds
    y = np.clip(data["coupon"] + rng.normal(0.0, 0.01, n), 0.001, 0.25)
    idx = np.arange(n, dtype=np.int64)
    max_threads = numba.config.NUMBA_NUM_THREADS
    out: dict = {
        "universe": {
            "unique_bonds": store.size,
            "tiled_bonds": n,
            "cashflows": int(off[-1]),
            "avg_cashflows_per_bond": float(off[-1]) / n,
        },
        "max_threads": max_threads,
    }

    # ---- price-from-yield throughput: four implementations
    sample = min(python_sample, n)
    t_py = _best(lambda: baselines.py_batch_dirty(off[: sample + 1], t, cf, freq, y), repeats=3)
    t_np = _best(lambda: baselines.numpy_batch_dirty(off, t, cf, freq, y), repeats=3)
    numba.set_num_threads(1)
    t_nb1 = _best(lambda: K.batch_dirty_from_yield(off, t, cf, freq, idx, y))
    numba.set_num_threads(max_threads)
    t_nbn = _best(lambda: K.batch_dirty_from_yield(off, t, cf, freq, idx, y))
    out["price_throughput_bonds_per_s"] = {
        "pure_python": sample / t_py,
        "numpy_vectorised": n / t_np,
        "numba_1_thread": n / t_nb1,
        f"numba_{max_threads}_threads": n / t_nbn,
    }

    # ---- other kernels (all threads)
    dirty = K.batch_dirty_from_yield(off, t, cf, freq, idx, y)
    guess = data["coupon"].copy()
    t_solve = _best(lambda: K.batch_solve_yield(off, t, cf, freq, idx, dirty, guess), repeats=3)
    t_risk = _best(lambda: K.batch_risk(off, t, cf, freq, idx, y), repeats=3)
    ys, iters, status = K.batch_solve_yield(off, t, cf, freq, idx, dirty, guess)
    out["yield_solve_throughput_bonds_per_s"] = n / t_solve
    out["risk_throughput_bonds_per_s"] = n / t_risk
    out["solver"] = {
        "converged_fraction": float(np.mean(status == K.STATUS_OK)),
        "mean_iterations": float(iters.mean()),
        "max_iterations": int(iters.max()),
        "max_abs_yield_roundtrip_error": float(np.max(np.abs(ys - y))),
    }

    # ---- thread scaling + determinism (identical hash at every thread count)
    scaling = {}
    hashes = set()
    counts = sorted({1, 2, 4, 8, max_threads} & set(range(1, max_threads + 1)))
    for k in counts:
        numba.set_num_threads(k)
        scaling[k] = n / _best(lambda: K.batch_dirty_from_yield(off, t, cf, freq, idx, y), repeats=3)
        hashes.add(hashlib.sha256(K.batch_dirty_from_yield(off, t, cf, freq, idx, y).tobytes()).hexdigest())
    numba.set_num_threads(max_threads)
    out["thread_scaling_bonds_per_s"] = {str(k): v for k, v in scaling.items()}
    out["deterministic_across_thread_counts"] = len(hashes) == 1

    # ---- compiled kernel vs readable reference (same op order)
    ref = np.array(baselines.py_batch_dirty(off[: sample + 1], t, cf, freq, y))
    fast = dirty[:sample]
    out["reference_parity"] = {
        "sample": sample,
        "bitwise_equal_fraction": float(np.mean(ref == fast)),
        "max_rel_diff": float(np.max(np.abs(ref - fast) / np.abs(ref))),
    }

    # ---- single-call latency (one bond per call)
    picks = rng.integers(0, store.size, latency_calls)
    slices = [(store.t[store.offsets[b] : store.offsets[b + 1]], store.cf[store.offsets[b] : store.offsets[b + 1]],
               float(store.freq[b])) for b in picks]
    targets = [float(K.dirty_from_yield(tt, cc, ff, 0.07)) for tt, cc, ff in slices]
    lat_price, lat_solve, lat_risk = [], [], []
    pc = time.perf_counter_ns
    with gc_paused():  # measure the engine, not the garbage collector
        for (tt, cc, ff), tgt in zip(slices, targets):
            a = pc(); K.dirty_from_yield(tt, cc, ff, 0.07); b = pc(); lat_price.append(b - a)
            a = pc(); K.solve_yield(tt, cc, ff, tgt, 0.05); b = pc(); lat_solve.append(b - a)
            a = pc(); K.risk_from_yield(tt, cc, ff, 0.07); b = pc(); lat_risk.append(b - a)
    out["latency"] = {
        "price_from_yield": _percentiles(lat_price),
        "yield_from_price": _percentiles(lat_solve),
        "full_risk": _percentiles(lat_risk),
        "calls": latency_calls,
    }
    out["cpu_count"] = os.cpu_count()
    return out
