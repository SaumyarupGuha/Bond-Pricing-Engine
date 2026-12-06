"""Shared fixtures and Hypothesis profiles.

Hypothesis runs DERANDOMIZED by default so CI is reproducible; set
HYPOTHESIS_PROFILE=thorough for a 10x deeper randomized search.
"""

from __future__ import annotations

import os
from datetime import date, datetime, time
from pathlib import Path

import pytest
from hypothesis import HealthCheck, settings

from bondengine import kernels

settings.register_profile(
    "default",
    max_examples=150,
    deadline=None,
    derandomize=True,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much, HealthCheck.data_too_large],
)
settings.register_profile(
    "thorough",
    max_examples=1500,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much, HealthCheck.data_too_large],
)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "sample"
TRADE_DATE = date(2026, 12, 4)
AS_OF = datetime.combine(TRADE_DATE, time(18, 0))


def pytest_sessionstart(session: pytest.Session) -> None:
    kernels.warmup()


@pytest.fixture(scope="session")
def sample_dir() -> Path:
    return SAMPLE


@pytest.fixture(scope="session")
def trade_date() -> date:
    return TRADE_DATE


@pytest.fixture(scope="session")
def sample_run():
    from bondengine.pipeline import run_files

    return run_files(SAMPLE / "bonds.csv", SAMPLE / "quotes.csv", TRADE_DATE, SAMPLE / "curves.csv")


@pytest.fixture(scope="session")
def synthetic_market():
    """A 400-bond out-of-sample universe with consistent quotes and curves."""
    from bondengine.compiler import CompileCache
    from bondengine.marketdata import build_snapshot
    from bondengine.synthetic import generate_curves, generate_quotes, generate_universe

    cache = CompileCache()
    specs = generate_universe(400, 99, TRADE_DATE, cache=cache)
    curves = generate_curves(99)
    truth: dict = {}
    quotes = generate_quotes(specs, TRADE_DATE, curves, 99, cache=cache, truth=truth)
    snap = build_snapshot(AS_OF, quotes, curves)
    return {"specs": specs, "curves": curves, "quotes": quotes, "snapshot": snap, "truth": truth, "cache": cache}
