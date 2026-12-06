# bondengine: a deterministic, high-throughput bond pricing engine

Yubi Engineering Campus Challenge, **Problem 1: High-Precision Bond Pricing Engine**.

The engine takes bond term sheets, market quotes and benchmark curves. For every bond it returns clean and dirty price, accrued interest, yield to maturity and yield to worst, durations, convexity, DV01, Z-spread, G-spread and key-rate durations. It also models price elasticity of demand and clears a uniform-price new-issue auction. Bad inputs are never dropped silently: each one comes back with a typed reason code.

## Run it (one command)

```bash
make run
```

`make run` builds the pinned Docker image and runs the full demo on the sample data. It then writes `out/report.html` (an HTML report with charts) plus CSV and JSON results. If `make` is not installed (for example on Windows), use the two Docker commands directly:

```bash
docker build -t bondengine:1.0.0 .
docker run --rm bondengine:1.0.0                                      # prints the summary to the console
docker run --rm -v "$PWD/out:/app/out" bondengine:1.0.0               # ...and also keeps out/report.html
```

Measured on an i5-12450H laptop (12 threads) with Docker Desktop 29.7.2:

| Step | Time |
|---|---|
| `docker build`, cold | ~3.5 min here, ~2.8 min of it downloading ~80 MB of wheels (numba/llvmlite/numpy); network-bound |
| `docker build`, source change only (dependency layer cached) | ~30 s |
| `docker run` (complete demo: sample + 5,000-bond synthetic universe + benchmarks + report) | **~24 s** |

Kernels are JIT-compiled during `docker build`, so `docker run` does not pay that cost.

### Tests

```bash
make docker-test                    # 239 tests inside the pinned container (~2 min)
uv sync --frozen && uv run pytest   # locally, with uv 0.11.16 and Python 3.12
```

## What the demo shows

1. **Sample data** (`data/sample/`): 21 bonds. Sixteen are valid and cover every supported convention, stub type and feature. Five are deliberately broken: maturity before issue, an ambiguous day count, an already-matured bond, an off-cycle first coupon, and a duplicate id. The quotes file contains a stale quote, a crossed quote, a duplicate, an unknown bond and a garbage row. Result: 14 bonds priced, and 7 rejected with reason codes.
2. **Out-of-sample universe**: 5,000 random bonds and quotes, generated from a seed and priced with known "true" spreads and yields hidden from the engine. The engine recovers them to 0.0004 bp.
3. **Incremental ticks**: single-quote and whole-curve updates reprice only the affected bonds, and the result is checked against a full reprice (max difference 3e-13).
4. **Benchmarks**: 250,000 bonds (13.9M cash flows) priced four ways: pure Python, NumPy, Numba with 1 thread, and Numba with all threads. The output also covers thread scaling, latency percentiles and a determinism hash.
5. **Demand and auction**: a constant-elasticity demand curve fitted with a robust confidence interval, a coverage check of that interval, and a uniform-price auction.
6. **Runtime invariant monitor**: nine invariants are re-checked on every production run (dirty = clean + accrued, yield-price round trip, duration bounds and others). Any violation makes the CLI exit with a non-zero code.

## Results (Docker run, Linux container, 12 threads)

| Metric | Value |
|---|---|
| Pricing throughput, Numba, 12 threads | **13.3 M bonds/s** (avg 55.5 cash flows each) |
| ... Numba 1 thread / NumPy vectorised / pure Python | 2.6 M / 0.95 M / 0.09 M bonds/s |
| Yield-from-price solve throughput | 1.6 M bonds/s; max 7 Newton iterations (mean 4.6), 100% converged |
| Single-bond latency p50 / p99 | price 0.94 / 3.1 µs; yield solve 2.8 / 22 µs |
| Batch kernel vs pure-Python reference | bit-for-bit identical (2,000 sampled bonds) |
| Same output for 1, 2, 4, 8 and 12 threads | yes (SHA-256 of all outputs) |
| Synthetic truth recovery | Z-spread error ≤ 0.00045 bp, YTM error ≤ 0.00026 bp |
| Demand-elasticity 95% CI empirical coverage | 94.7% over 300 trials |

`out/benchmarks.json`, `out/summary.json` and `out/audit.json` hold the full figures. `audit.json` also records input SHA-256 hashes, package versions and the git commit.

## Architecture

```
 term sheets ──► COMPILE (Python, cached per bond+settlement)           ┐ slow, convention-heavy,
   bonds.csv     schedule → cash flows → accrued, discount exponents t_k │ runs once per bond/day
                 → flat CSR arrays: offsets | t | cf | tau | freq        ┘
                                     │
 quotes.csv  ──► MarketSnapshot (quality gates, dedup, curve bootstrap, content hash)
 curves.csv                          │
                                     ▼
                 EVALUATE (Numba kernels, parallel across bonds)         ┐ fast, pure arithmetic,
                 solve yield → price, risk → Z-spread, G-spread, YTW     ┘ runs on every tick
                                     │
                 PricingResult (immutable, published atomically) ─► CSV / HTML report / REST API
```

The core idea is to split *understanding the contract* (dates, conventions, stubs; slow and branchy) from *doing the arithmetic* (fast and branch-free). Compile runs once per bond and settlement date, and the result is cached. Evaluation then reduces to tight loops over contiguous arrays. Intraday, only evaluation runs.

| Module | Responsibility |
|---|---|
| `conventions`, `dates`, `daycount`, `calendar` | Enums and strict parsers; month arithmetic with month-end rules; seven day counts (Strategy pattern); holiday calendars and business-day rolls |
| `termsheet` | Immutable, validated `BondSpec`; content hash `spec_hash` |
| `schedule`, `cashflows` | Backward/forward schedule generation with front/back stubs and EOM; amortization, calls, redemption premium |
| `compiler` | Settlement → arrays; thread-safe LRU `CompileCache`; CSR `CashFlowStore` |
| `kernels` | Numba kernels: price, risk, safeguarded Newton yield solver, curve discounting, Z-spread, par yield |
| `curves`, `spreads` | Log-linear discount curve, par/zero bootstrap (Brent); Z-/G-spread, key-rate durations |
| `marketdata` | Quote parsing, quality gates, deterministic dedup, immutable snapshot with content hash |
| `engine` | Full and incremental repricing; single-writer / many-reader publication |
| `invariants` | Runtime invariant monitor |
| `demand`, `auction`, `settlement` | Elasticity (OLS + HC1 CI), uniform-price auction, `Decimal` settlement amounts |
| `synthetic`, `benchmark`, `baselines`, `report`, `demo`, `cli`, `api` | Seeded data generator, benchmarks vs baselines, HTML report, entry points |

## Pricing conventions

- **Price–yield** (street/ICMA): `Dirty = Σ cf_k · (1 + y/f)^(−t_k)`. Here `t_k` counts coupon periods from settlement to each **unadjusted** coupon date:
  - first period: `t_1 = f·(yf(period) − yf(last coupon → settle))`, computed "E − A" (whole period minus the elapsed part);
  - regular periods: `+1`;
  - stubs: `+f·yf(stub)`.
- **Accrued interest**: `coupon × yf(last coupon → settle)`. Inside an ex-coupon window it is **negative**, because the buyer will not receive the next coupon.
- **Amortizers**: prices are quoted per 100 of *outstanding* face.
- **Day counts**: ACT/360, ACT/365F, ACT/ACT-ISDA, ACT/ACT-ICMA (with notional reference periods for stubs), 30/360 (bond basis), 30E/360, 30E/360-ISDA. Ambiguous inputs such as `ACT/ACT` are rejected rather than guessed.
- **Business days**: FOLLOWING, MODIFIED_FOLLOWING, PRECEDING, MODIFIED_PRECEDING, UNADJUSTED. Calendars: `NULL`, `WEEKENDS`, `IN` (illustrative), or any JSON file passed to `register_calendar_file`.
- **Curve analytics**: log-linear discount factors bootstrapped from par/zero quotes. Z-spread is continuously compounded over ACT/365F time to the cash payment date.

Schedules, coupons, accrued interest, clean price, yield and every day count are verified against **QuantLib 1.44** on random bonds (see `tests/parity`).

## Input formats

**`bonds.csv`** (or `.json`, a list of the same objects). Column names are case-insensitive and extra columns are ignored.

| Column | Required | Example | Notes |
|---|---|---|---|
| `bond_id` | yes | `GSEC-2031` | unique |
| `issue_date`, `maturity_date` | yes | `2021-06-15` | ISO 8601 |
| `coupon_rate` | yes | `0.061` | decimal (6.10%) |
| `frequency` | yes | `2` | 1, 2, 4 or 12 |
| `day_count` | yes | `30/360` | accrual convention |
| `yield_day_count` | | `ACT/ACT-ICMA` | default: same as accrual for 30/360 family, else ICMA |
| `business_day_convention` | | `FOLLOWING` | default FOLLOWING |
| `calendar` | | `IN` | default WEEKENDS |
| `settlement_lag` | | `1` | T+n business days |
| `redemption_pct` | | `100` | per 100 of outstanding face |
| `first_coupon_date`, `penultimate_coupon_date` | | | front / back stub |
| `end_of_month` | | `true` | month-end roll rule |
| `ex_coupon_days` | | `7` | 0–31 calendar days |
| `amortization` | | `2027-06-15:0.25;2028-06-15:0.25` | coupon date : fraction of original face |
| `call_schedule` | | `2029-03-15:101` | coupon date : call price |
| `curve_id` | | `GSEC` | benchmark curve for spreads |

**`quotes.csv`**: `bond_id, quote_type (clean_price|yield), bid, ask, timestamp` (ISO 8601; time zones are normalised to UTC). Quality gates reject non-finite, non-positive, out-of-bounds, crossed, stale (>5 days) and future-dated quotes. A wide spread produces a warning. For duplicates, the latest quote wins.

**`curves.csv`**: `curve_id, kind (par|zero), tenor_years, rate, frequency`.

## Outputs

`pricing_results.csv` has one row per input bond (the row count always equals the input count). Columns:
- `status` (`OK` or a reason code) and `message`;
- prices: clean, dirty, accrued;
- yields: ytm, ytw, ytw_date;
- risk: modified/Macaulay duration, convexity, dv01, yield_elasticity;
- spreads: z_spread, g_spread;
- quote_mid and solver_iterations.

Reason codes:
- term-sheet and settlement errors: `INVALID_TERM_SHEET`, `UNSUPPORTED_CONVENTION`, `INVALID_SETTLEMENT`, `DUPLICATE_BOND_ID`;
- quote problems: `NO_QUOTE`;
- solver failures: `PRICE_OUT_OF_RANGE`, `SOLVER_MAX_ITER`, `BAD_SOLVER_INPUT`, `NUMERIC_ERROR`.

## Command line and REST API

```bash
bondengine demo      [--data data/sample] [--out out] [--synthetic-bonds 5000] [--bench-bonds 250000]
bondengine price     --bonds B.csv --quotes Q.csv [--curves C.csv] --trade-date 2026-12-04 [--out res.csv]
bondengine cashflows --bonds B.csv --bond-id ID --trade-date 2026-12-04 (--clean 101.2 | --yield 0.07)
bondengine generate  --n 1000 --seed 7 --out syn/        # out-of-sample bonds/quotes/curves files
bondengine bench | warmup | serve [--host 0.0.0.0 --port 8000]
```

Inside Docker, prefix these with `docker run --rm bondengine:1.0.0`, for example `docker run --rm bondengine:1.0.0 generate --n 50 --seed 1 --out /tmp/x`.

The REST API is started with `make serve`, then interactive docs are at `http://localhost:8000/docs`. Endpoints: `GET /health`, `GET /v1/conventions`, `POST /v1/analytics` (term sheet + trade date + clean price **or** yield, optional curve), and `POST /v1/auction`. Domain errors return HTTP 422 with `{code, message}`.

## Tests: 239, all automated

| Suite | What it proves |
|---|---|
| `tests/unit` | Each module in isolation, plus CLI, API, concurrency (readers never see a half-written result) and the end-to-end demo |
| `tests/property` | Core invariants on random term sheets (Hypothesis): price decreasing and convex in yield, par at coupon yield, yield↔price round trip, Σ discounted CF = dirty, accrued bounds, schedule contiguity, duration bounds, analytic risk = finite differences, batch kernel = reference bit-for-bit, Z-spread recovery, YTW ≤ YTM |
| `tests/parity` | Numerical parity with QuantLib: schedules, coupons, accrued, clean price, yield, day counts |
| `tests/edge` | Leap days, month ends, settlement on coupon/issue/ex-date, 1 day to maturity, 40-year monthly, zero coupon, yields −90% to +2500%, holiday rolls, PRECEDING at maturity |
| `tests/adversarial` | Fuzzed CSV/JSON files and API payloads: never crash, never drop a row, never return HTTP 500; hostile quotes; empty, binary and huge files; a 3,000-bond universe |
| `tests/determinism` | Bit-identical output across thread counts, input order, cold/warm cache and separate processes with different hash seeds |

Hypothesis runs derandomized by default (reproducible CI). Run `HYPOTHESIS_PROFILE=thorough uv run pytest` for a 10× deeper random search. Warnings are errors.

## Reproducibility

- Base images are pinned by digest.
- `uv.lock` pins every package (with hashes), and installs use `--frozen`.
- Numba runs with `fastmath=False`.
- Every random source is seeded.
- Results carry a snapshot content hash, and `audit.json` records input hashes and versions.

## Documents

- [SUBMISSION.md](SUBMISSION.md): the technical write-up.
- [docs/INTERVIEW_GUIDE.md](docs/INTERVIEW_GUIDE.md): plain-language walkthrough of the concepts, design decisions and likely questions.
