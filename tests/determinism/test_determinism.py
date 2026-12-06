"""Same inputs => bit-identical outputs, whatever the thread count, input order,
hash seed or process.

Why this holds by construction:
* fastmath is OFF, so the compiler may not reorder floating-point operations;
* each bond's sum runs sequentially inside ONE thread (parallelism is across
  bonds, never inside a sum), so the thread count cannot change any result;
* nothing depends on dict/set iteration order of hashed objects, wall-clock
  time or unseeded randomness (synthetic data uses explicit seeds).
"""

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numba
import numpy as np
import pytest

from bondengine import kernels as K
from bondengine.compiler import CompileCache
from bondengine.engine import FLOAT_COLUMNS, PricingEngine
from bondengine.io import load_bonds
from bondengine.marketdata import build_snapshot
from bondengine.synthetic import generate_curves, generate_quotes, generate_universe
from tests.conftest import AS_OF, ROOT, SAMPLE, TRADE_DATE

THREADS = sorted({1, 2, numba.config.NUMBA_NUM_THREADS})


def digest(result) -> str:
    h = hashlib.sha256()
    for c in FLOAT_COLUMNS:
        h.update(np.ascontiguousarray(result[c]).tobytes())
    h.update(repr((result.bond_ids, result.status, result.ytw_date)).encode())
    return h.hexdigest()


@pytest.fixture(scope="module")
def market():
    cache = CompileCache()
    specs = generate_universe(1500, 11, TRADE_DATE, cache=cache)
    curves = generate_curves(11)
    quotes = generate_quotes(specs, TRADE_DATE, curves, 11, cache=cache)
    return specs, curves, quotes, cache


def test_kernels_bitwise_identical_across_thread_counts(market):
    specs, curves, quotes, cache = market
    store = PricingEngine(specs, TRADE_DATE, cache=cache).store
    idx = np.arange(store.size, dtype=np.int64)
    y = np.linspace(-0.01, 0.2, store.size)
    target = K.batch_dirty_from_yield(store.offsets, store.t, store.cf, store.freq, idx, y)
    outputs = []
    try:
        for k in THREADS:
            numba.set_num_threads(k)
            p = K.batch_dirty_from_yield(store.offsets, store.t, store.cf, store.freq, idx, y)
            risk = K.batch_risk(store.offsets, store.t, store.cf, store.freq, idx, y)
            ys, it, _ = K.batch_solve_yield(store.offsets, store.t, store.cf, store.freq, idx, target,
                                            np.full(store.size, 0.07))
            outputs.append(b"".join(np.ascontiguousarray(a).tobytes() for a in (p, *risk, ys, it)))
    finally:
        numba.set_num_threads(numba.config.NUMBA_NUM_THREADS)
    assert len(set(outputs)) == 1


def test_engine_identical_across_thread_counts_and_repeats(market):
    specs, curves, quotes, cache = market
    snap = build_snapshot(AS_OF, quotes, curves)
    digests = set()
    try:
        for k in THREADS:
            numba.set_num_threads(k)
            digests.add(digest(PricingEngine(specs, TRADE_DATE, cache=cache).price(snap)))
            digests.add(digest(PricingEngine(specs, TRADE_DATE, cache=CompileCache()).price(snap)))  # cold cache
    finally:
        numba.set_num_threads(numba.config.NUMBA_NUM_THREADS)
    assert len(digests) == 1


def test_input_order_does_not_change_any_bonds_numbers(market):
    specs, curves, quotes, cache = market
    a = PricingEngine(specs, TRADE_DATE, cache=cache).price(build_snapshot(AS_OF, quotes, curves))
    rev = PricingEngine(specs[::-1], TRADE_DATE, cache=cache).price(build_snapshot(AS_OF, quotes[::-1], curves))
    assert a.snapshot_id == rev.snapshot_id
    order = [rev.index_of(b) for b in a.bond_ids]
    for c in FLOAT_COLUMNS:
        assert np.array_equal(a[c], rev[c][order], equal_nan=True), c


def test_synthetic_generation_is_seeded():
    one = [s.spec_hash for s in generate_universe(200, 5, TRADE_DATE)]
    two = [s.spec_hash for s in generate_universe(200, 5, TRADE_DATE)]
    other = [s.spec_hash for s in generate_universe(200, 6, TRADE_DATE)]
    assert one == two and one != other
    assert generate_curves(5) == generate_curves(5)


def test_spec_hash_is_content_based():
    specs, _ = load_bonds(SAMPLE / "bonds.csv")
    again, _ = load_bonds(SAMPLE / "bonds.csv")
    assert [s.spec_hash for s in specs] == [s.spec_hash for s in again]
    assert len({s.spec_hash for s in specs}) == len(specs)


def test_separate_processes_with_different_hash_seeds_write_identical_files(tmp_path):
    """Strongest form: fresh interpreters, randomised str hashing, different thread counts."""
    outs = []
    for seed, threads in (("1", "1"), ("12345", str(numba.config.NUMBA_NUM_THREADS))):
        out = tmp_path / f"res_{seed}.csv"
        env = {**os.environ, "PYTHONHASHSEED": seed, "NUMBA_NUM_THREADS": threads}
        proc = subprocess.run(
            [sys.executable, "-m", "bondengine", "price", "--bonds", str(SAMPLE / "bonds.csv"),
             "--quotes", str(SAMPLE / "quotes.csv"), "--curves", str(SAMPLE / "curves.csv"),
             "--trade-date", "2026-12-04", "--out", str(out)],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=600,
        )
        assert proc.returncode == 0, proc.stderr
        outs.append(Path(out).read_bytes())
    assert outs[0] == outs[1] and len(outs[0]) > 1000
