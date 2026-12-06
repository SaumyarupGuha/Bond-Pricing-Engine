**Submission Header:** Problem 1: High-Precision Bond Pricing Engine
**Candidate Name:** Saumyarup Guha
**Institution & Roll Identifier:** Vellore Institute of Technology | 23BDS1128
**GitHub Repository Link:** https://github.com/SaumyarupGuha/-Bond-Pricing-Engine
**Target Commit Hash:** 62579aa3c8d73fda72f3afbe8bd878cc8f59b824

## 1. Problem Definition
Turn term sheets and market quotes into prices and risk: exact under real conventions, bit-reproducible, fast enough to reprice every tick, rejecting bad data with a reason, never crashing.

## 2. Solution Approach with Use Case
A desk supplies bonds, quotes and curves as CSV, then runs `bondengine price`:
1. Term sheets are validated; failures get typed codes (e.g. `UNSUPPORTED_CONVENTION` for an ambiguous "ACT/ACT").
2. Each bond is **compiled** once per settlement date (schedule, cash flows, accrued) and cached.
3. Quotes pass quality gates (stale, crossed, bounds, duplicates) into an immutable, hashed snapshot; curves are bootstrapped.
4. Kernels solve yields, then compute price, durations, convexity, DV01, YTW, Z-/G-spread and key-rate durations.
5. `update()` reprices only bonds whose quote or curve changed.
6. Demand elasticity is fitted with a confidence interval, and a uniform-price auction clears new issues.

**Trade-offs:** street/ICMA conventions, as desks quote; ambiguous input rejected, never guessed; correctness before speed (`fastmath` off).

## 3. User Interface
- CLI: demo, price, cashflows, generate, bench, serve.
- REST API: FastAPI/OpenAPI; errors return 422 `{code, message}`.
- HTML report with charts and rejection reasons.

## 4. System Architecture & Technical Approach
**Formulation:**
- Price: `P = Î£ cf_k (1+y/f)^(âˆ’t_k)` over unadjusted coupon dates.
- Discount exponents: `t_1` = unexpired fraction of the current period (E âˆ’ A), then +1 per period, or `fÂ·yf(stub)` for a stub.
- ACT/ACT-ICMA measures stubs against notional reference periods.
- Ex-coupon accrued is negative.
- Curves: log-linear discount factors, bootstrapped with Brent's method.
- Demand: `ln Q = ln A âˆ’ Îµ ln P` by OLS with HC1 robust errors.

**Data structures and algorithms:**
- **CSR cash-flow store** (offsets plus flat `t`/`cf`/`tau` arrays): contiguous, cache-friendly, no Python objects in the hot path.
- **Numba** kernels parallelise across bonds; each bond's sum stays sequential.
- **Safeguarded Newton** yield solver: analytic derivative, a bracket that always contains the root, bisection fallback. Price is monotone and convex in yield, so it converges in at most 7 iterations.

## 5. Invariants, Concurrency & Edge Conditions
**Property-tested invariants** (9 also re-checked on every production run): dirty = clean + accrued; price strictly decreasing and convex in yield; par at the coupon yield; yieldâ†”price round trip; Î£ discounted cash flows = dirty price; accrued within Â±coupon; contiguous schedules conserving principal; 0 < Macaulay duration â‰¤ maturity; analytic risk = finite differences; YTW â‰¤ YTM; Z-spread recovery; the auction never over-allots; rows in = priced + rejected.

**Parity:** schedules, coupons, accrued, price, yield and all day counts match QuantLib 1.44.

**Determinism:** bit-identical outputs across thread counts, input order, cache state and processes with different hash seeds.

**Concurrency:** a single writer publishes immutable results by atomic reference swap; readers never see a half-written result.

**Edge and adversarial cases:** leap days, month ends, settlement on coupon/ex-dates, one day to maturity, 40-year monthly bonds, zero coupons, yields from âˆ’90% to +2500%. Fuzzed CSV/JSON/API inputs, NaN/inf, binary files: no crash, no dropped row, no HTTP 500.

## 6. Empirical Benchmarks
**Environment:** i5-12450H (12 threads), Docker 29.7.2 Linux container, Python 3.12.16, Numba 0.68.1. Universe: 250,000 bonds, 13.9M cash flows; best of 5 runs.

| Implementation | Bonds/s |
|---|---|
| Pure Python | 0.09 M |
| NumPy | 0.95 M |
| Numba, 1 thread | 2.6 M |
| Numba, 12 threads | **13.3 M** (~150Ã—) |

- Yield solve: 1.6 M bonds/s.
- Latency p50/p99: price 0.94/3.1 Âµs; yield solve 2.8/22 Âµs.
- Hidden-truth recovery (5,000 synthetic bonds): Z-spread error â‰¤0.00045 bp.
- Elasticity CI coverage: 94.7% (nominal 95%).

## 7. Trade-Off Analysis & Scalability Limits
**Trade-offs:**
- Compile-once trades ~1.3 KB of arrays per bond for microsecond evaluation.
- Bit-determinism forgoes `fastmath` reordering.
- QuantLib parity holds within a documented domain (unadjusted discounting).

**Bottlenecks at 10Ã— scale (2.5M bonds):**
1. **Compile** (Python, ~1.7k bonds/s, ~24 min cold). Remedy: process pool sharded by bond, persisted memory-mapped store, recompile only on settlement roll.
2. **Snapshot diff**: O(all quotes) per tick (~7 ms at 5k bonds). Remedy: event-sourced quotes with a per-bond dirty set.
3. **Memory bandwidth**: efficiency cores add little. Remedy: shard by curve across processes or machines.

## 8. AI Assistance Audit Log
**Tools:** Claude Code (Claude Opus) for code, tests and docs; every change gated by tests and QuantLib parity.

**Flawed AI output, diagnosed and fixed:** **30/360 discounting:** the AI took the first discount exponent from days(settlement, next coupon). 30/360 is not additive (Feb-28â†’Mar-31 = 33 days, Mar-31â†’Apr-30 = 30, Feb-28â†’Apr-30 = 62), so accrued + remaining â‰  one period. QuantLib parity caught the yield mismatch; fix: remaining = E âˆ’ A.
