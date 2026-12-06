"""EVALUATE phase: price a whole universe against a market snapshot.

Flow for every bond (vectorised across bonds by the kernels):

  quote (clean price)  --solve-->  yield  --risk kernel-->  dirty, durations...
  quote (yield)        ----------> yield  --risk kernel-->  dirty, durations...
  dirty + curve        --solve-->  Z-spread;   ytm - par(curve)  -> G-spread
  callable bonds       --solve per call date-->  yield-to-worst

Full vs incremental
-------------------
``price(snapshot)`` reprices everything.  ``update(snapshot)`` diffs the new
snapshot against the last one and reprices ONLY bonds whose quote changed or
whose benchmark curve changed - the common case intraday.  The test suite
proves incremental == full.

Concurrency model (single writer, many readers)
-----------------------------------------------
A ``PricingResult`` is immutable.  The writer builds a complete new result,
then publishes it with ONE reference assignment (atomic in CPython).  Readers
grab ``engine.result`` once and see a consistent snapshot - never a mix of old
and new rows - without taking any lock.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from types import MappingProxyType

import numpy as np

from . import kernels as K
from .compiler import CompileCache, compile_universe
from .marketdata import MarketSnapshot
from .termsheet import BondSpec

FLOAT_COLUMNS = (
    "clean",
    "dirty",
    "accrued",
    "ytm",
    "ytw",
    "modified_duration",
    "macaulay_duration",
    "convexity",
    "dv01",
    "yield_elasticity",
    "z_spread",
    "g_spread",
    "quote_mid",
)


@dataclass(frozen=True)
class PricingResult:
    snapshot_id: str
    trade_date: date
    bond_ids: tuple[str, ...]
    settlement: tuple[date, ...]
    status: tuple[str, ...]  # "OK" or an error code
    messages: tuple[str, ...]
    quote_type: tuple[str, ...]
    ytw_date: tuple[date | None, ...]
    iterations: np.ndarray
    values: Mapping[str, np.ndarray]
    compile_rejections: tuple[tuple[str, str, str], ...]

    def __getitem__(self, column: str) -> np.ndarray:
        return self.values[column]

    @property
    def n_input(self) -> int:
        return len(self.bond_ids) + len(self.compile_rejections)

    @property
    def n_ok(self) -> int:
        return sum(1 for s in self.status if s == "OK")

    @property
    def n_rejected(self) -> int:
        return self.n_input - self.n_ok

    def index_of(self, bond_id: str) -> int:
        return self.bond_ids.index(bond_id)

    def rows(self) -> list[dict]:
        out = []
        for i, bid in enumerate(self.bond_ids):
            row = {
                "bond_id": bid,
                "status": self.status[i],
                "settlement": self.settlement[i].isoformat(),
                "quote_type": self.quote_type[i],
            }
            for c in FLOAT_COLUMNS:
                row[c] = float(self.values[c][i])
            row["ytw_date"] = self.ytw_date[i].isoformat() if self.ytw_date[i] else ""
            row["solver_iterations"] = int(self.iterations[i])
            row["message"] = self.messages[i]
            out.append(row)
        for bid, code, msg in self.compile_rejections:
            row = {"bond_id": bid, "status": code, "settlement": "", "quote_type": ""}
            row.update({c: math.nan for c in FLOAT_COLUMNS})
            row.update({"ytw_date": "", "solver_iterations": 0, "message": msg})
            out.append(row)
        return out


@dataclass
class _Partial:
    values: dict[str, np.ndarray]
    status: list[str]
    messages: list[str]
    quote_type: list[str]
    ytw_date: list[date | None]
    iterations: np.ndarray


class PricingEngine:
    def __init__(
        self,
        specs: list[BondSpec],
        trade_date: date,
        *,
        cache: CompileCache | None = None,
        warm_start: bool = True,
        extra_rejections: tuple[tuple[str, str, str], ...] = (),
    ) -> None:
        report = compile_universe(specs, trade_date, cache)
        self.store = report.store
        self.trade_date = trade_date
        self.warm_start = warm_start
        self.compile_rejections = tuple(extra_rejections) + report.rejected
        self.bond_ids = tuple(b.spec.bond_id for b in self.store.bonds)
        self._curve_members: dict[str, set[int]] = {}
        for i, b in enumerate(self.store.bonds):
            if b.spec.curve_id:
                self._curve_members.setdefault(b.spec.curve_id, set()).add(i)
        self._tau_last = np.array([b.tau[-1] for b in self.store.bonds]) if self.store.size else np.zeros(0)
        self._state: tuple[MarketSnapshot, PricingResult] | None = None
        self._write_lock = threading.Lock()
        self.last_update_size = 0

    # ---------------------------------------------------------------- public
    @property
    def result(self) -> PricingResult | None:
        state = self._state  # single read => consistent (snapshot, result) pair
        return None if state is None else state[1]

    def price(self, snapshot: MarketSnapshot) -> PricingResult:
        """Full reprice of every bond (deterministic: guesses = coupon rates)."""
        with self._write_lock:
            return self._price_locked(snapshot)

    def _price_locked(self, snapshot: MarketSnapshot) -> PricingResult:
        idx = np.arange(self.store.size, dtype=np.int64)
        part = self._compute(snapshot, idx, self.store.coupon_rate.copy())
        result = self._assemble(snapshot, part)
        self._state = (snapshot, result)  # atomic publish
        self.last_update_size = idx.size
        return result

    def update(self, snapshot: MarketSnapshot) -> PricingResult:
        """Incremental reprice: only bonds whose quote or curve changed."""
        with self._write_lock:
            state = self._state
            if state is None:
                return self._price_locked(snapshot)
            prev_snap, prev = state
            changed: set[int] = set()
            for i, bid in enumerate(self.bond_ids):
                if prev_snap.quotes.get(bid) != snapshot.quotes.get(bid):
                    changed.add(i)
            for cid in set(prev_snap.curve_inputs) | set(snapshot.curve_inputs):
                if prev_snap.curve_inputs.get(cid) != snapshot.curve_inputs.get(cid):
                    changed |= self._curve_members.get(cid, set())
            idx = np.array(sorted(changed), dtype=np.int64)
            guesses = self.store.coupon_rate[idx].copy()
            if self.warm_start and idx.size:
                prev_y = prev.values["ytm"][idx]
                ok = np.isfinite(prev_y)
                guesses[ok] = prev_y[ok]
            part = self._compute(snapshot, idx, guesses)
            result = self._merge(snapshot, prev, idx, part)
            self._state = (snapshot, result)  # atomic publish
            self.last_update_size = idx.size
            return result

    # -------------------------------------------------------------- internals
    def _compute(self, snap: MarketSnapshot, idx: np.ndarray, guesses: np.ndarray) -> _Partial:
        st = self.store
        n = idx.size
        vals = {c: np.full(n, np.nan) for c in FLOAT_COLUMNS}
        iters = np.zeros(n, dtype=np.int64)
        status = ["OK"] * n
        msgs = [""] * n
        qtypes = [""] * n
        ytw_date: list[date | None] = [None] * n
        y = np.full(n, np.nan)

        price_rows: list[int] = []
        targets: list[float] = []
        for j in range(n):
            b = int(idx[j])
            q = snap.quotes.get(self.bond_ids[b])
            if q is None:
                status[j], msgs[j] = "NO_QUOTE", "no valid quote in snapshot"
                continue
            qtypes[j] = q.quote_type
            vals["quote_mid"][j] = q.mid
            if q.quote_type == "clean_price":
                price_rows.append(j)
                targets.append(q.mid + st.accrued[b])
            else:
                y[j] = q.mid

        if price_rows:
            pr = np.array(price_rows, dtype=np.int64)
            yy, it, stat = K.batch_solve_yield(
                st.offsets, st.t, st.cf, st.freq, idx[pr], np.array(targets), np.ascontiguousarray(guesses[pr])
            )
            iters[pr] = it
            for k, j in enumerate(price_rows):
                if stat[k] == K.STATUS_OK:
                    y[j] = yy[k]
                else:
                    status[j] = K.STATUS_NAMES[int(stat[k])]
                    msgs[j] = f"yield solve failed for dirty price {targets[k]!r}"

        ok = np.array([j for j in range(n) if status[j] == "OK"], dtype=np.int64)
        if ok.size:
            sub = idx[ok]
            dirty, mod, mac, cvx, dv01 = K.batch_risk(st.offsets, st.t, st.cf, st.freq, sub, y[ok])
            vals["dirty"][ok] = dirty
            vals["accrued"][ok] = st.accrued[sub]
            vals["clean"][ok] = dirty - st.accrued[sub]
            vals["ytm"][ok] = y[ok]
            vals["ytw"][ok] = y[ok]
            vals["modified_duration"][ok] = mod
            vals["macaulay_duration"][ok] = mac
            vals["convexity"][ok] = cvx
            vals["dv01"][ok] = dv01
            vals["yield_elasticity"][ok] = -mod * y[ok]
            for k, j in enumerate(ok):
                if not (math.isfinite(dirty[k]) and dirty[k] > 0.0 and math.isfinite(mod[k])):
                    status[j], msgs[j] = "NUMERIC_ERROR", "non-finite analytics (yield outside admissible range)"
                    for c in FLOAT_COLUMNS:
                        if c != "quote_mid":
                            vals[c][j] = np.nan
                else:
                    ytw_date[j] = st.bonds[int(idx[j])].spec.maturity_date

        self._yield_to_worst(idx, vals, status, ytw_date)
        self._curve_analytics(snap, idx, vals, status, msgs)
        return _Partial(vals, status, msgs, qtypes, ytw_date, iters)

    def _yield_to_worst(self, idx, vals, status, ytw_date) -> None:
        for j in range(idx.size):
            cb = self.store.bonds[int(idx[j])]
            if not cb.calls or status[j] != "OK":
                continue
            dirty, f = vals["dirty"][j], float(cb.frequency)
            for w in cb.calls:
                yc, _, s = K.solve_yield(w.t, w.cf, f, dirty, vals["ytw"][j])
                if s == K.STATUS_OK and yc < vals["ytw"][j]:
                    vals["ytw"][j] = yc
                    ytw_date[j] = w.redemption_date

    def _curve_analytics(self, snap, idx, vals, status, msgs) -> None:
        st = self.store
        groups: dict[str, list[int]] = {}
        for j in range(idx.size):
            cid = st.bonds[int(idx[j])].spec.curve_id
            if cid and status[j] == "OK":
                groups.setdefault(cid, []).append(j)
        for cid, rows in groups.items():
            curve = snap.curves.get(cid)
            if curve is None:
                for j in rows:
                    msgs[j] = f"curve {cid} unavailable: spreads not computed"
                continue
            r = np.array(rows, dtype=np.int64)
            sub = idx[r]
            ts = np.array([curve.time(st.bonds[int(b)].settlement) for b in sub])
            z, _, zs = K.batch_solve_zspread(
                st.offsets, st.tau, st.cf, sub, ts, curve.node_t, curve.node_logdf,
                np.ascontiguousarray(vals["dirty"][r]), np.zeros(r.size),
            )
            par = K.batch_par_yield(curve.node_t, curve.node_logdf, self._tau_last[sub], st.freq[sub])
            for k, j in enumerate(rows):
                if zs[k] == K.STATUS_OK:
                    vals["z_spread"][j] = z[k]
                else:
                    msgs[j] = f"Z-spread solve failed ({K.STATUS_NAMES[int(zs[k])]})"
                vals["g_spread"][j] = vals["ytm"][j] - par[k]

    def _assemble(self, snap: MarketSnapshot, part: _Partial) -> PricingResult:
        for arr in part.values.values():
            arr.setflags(write=False)
        part.iterations.setflags(write=False)
        return PricingResult(
            snapshot_id=snap.snapshot_id,
            trade_date=self.trade_date,
            bond_ids=self.bond_ids,
            settlement=tuple(b.settlement for b in self.store.bonds),
            status=tuple(part.status),
            messages=tuple(part.messages),
            quote_type=tuple(part.quote_type),
            ytw_date=tuple(part.ytw_date),
            iterations=part.iterations,
            values=MappingProxyType(part.values),
            compile_rejections=self.compile_rejections,
        )

    def _merge(self, snap: MarketSnapshot, prev: PricingResult, idx: np.ndarray, part: _Partial) -> PricingResult:
        vals = {c: prev.values[c].copy() for c in FLOAT_COLUMNS}
        iters = prev.iterations.copy()
        status, msgs = list(prev.status), list(prev.messages)
        qtypes, ytw_date = list(prev.quote_type), list(prev.ytw_date)
        for c in FLOAT_COLUMNS:
            vals[c][idx] = part.values[c]
        iters[idx] = part.iterations
        for k, b in enumerate(idx):
            b = int(b)
            status[b], msgs[b] = part.status[k], part.messages[k]
            qtypes[b], ytw_date[b] = part.quote_type[k], part.ytw_date[k]
        return self._assemble(snap, _Partial(vals, status, msgs, qtypes, ytw_date, iters))
