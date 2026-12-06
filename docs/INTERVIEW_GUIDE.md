# Interview Guide: understanding and defending `bondengine`

This guide is for you, the person presenting the project. It explains every concept in plain language, says *why* each design decision was made, tells the real stories of bugs the tests caught, and closes with likely interview questions and model answers. Read it top to bottom once, then use the question bank to rehearse.

**Contents**
1. [The 60-second pitch](#1-the-60-second-pitch)
2. [Bond basics, from zero](#2-bond-basics-from-zero)
3. [Market conventions (where engines break)](#3-market-conventions-where-engines-break)
4. [The maths, step by step](#4-the-maths-step-by-step)
5. [Curves and spreads](#5-curves-and-spreads)
6. [Price elasticity of demand and the auction](#6-price-elasticity-of-demand-and-the-auction)
7. [Software architecture](#7-software-architecture)
8. [Performance: what makes it fast](#8-performance-what-makes-it-fast)
9. [Determinism and concurrency](#9-determinism-and-concurrency)
10. [Testing strategy](#10-testing-strategy)
11. [Bugs the tests caught (your best interview stories)](#11-bugs-the-tests-caught-your-best-interview-stories)
12. [Trade-offs and scaling 10×](#12-trade-offs-and-scaling-10)
13. [Live-change drills: where you would edit the code](#13-live-change-drills-where-you-would-edit-the-code)
14. [Question bank with answers](#14-question-bank-with-answers)
15. [File map and glossary](#15-file-map-and-glossary)

---

## 1. The 60-second pitch

> "I built a bond pricing engine that turns term sheets and market quotes into prices and risk numbers for an entire bond universe.
>
> The key design idea is a **compile / evaluate split**. Understanding a bond's contract (its dates, conventions and stubs) is slow and full of special cases, but it only changes once a day. So I *compile* each bond once into flat arrays of cash flows and discount times. Pricing then becomes a tight numeric loop over those arrays, JIT-compiled with Numba and run in parallel across bonds.
>
> That gives about **13 million bond prices a second** on a laptop, roughly 150 times pure Python. The output is **bit-for-bit identical** whatever the thread count.
>
> Correctness is proven three ways: property-based tests of financial invariants on random bonds, exact numerical parity with QuantLib (the industry reference library), and adversarial fuzzing that shows no input can crash it or make it silently drop a row. Every rejected bond comes back with a reason code. It runs end to end with one Docker command in about 24 seconds."

**The 3-minute version** walks the architecture diagram in the README: compile → snapshot → evaluate → publish. Then tell one bug story from [section 11](#11-bugs-the-tests-caught-your-best-interview-stories); the E − A story is the best one.

---

## 2. Bond basics, from zero

A **bond** is a loan you can trade. The issuer borrows money and promises:
- **coupons**: regular interest payments, e.g. 7% a year paid as 3.5 every six months per 100 of face value;
- **principal**: repayment of the **face value** (usually 100) at **maturity**.

### Worked example (numbers computed by this engine)

Take a 7% semiannual bond, 30/360, issued 15-Jan-2024, maturing 15-Jan-2030. We buy it on trade date 4-Dec-2026, so settlement is 7-Dec-2026. Remaining cash flows: six coupons of 3.5, then 103.5 at maturity, seven payments in all.

**Accrued interest.** The last coupon was paid on 15-Jul-2026. The seller held the bond for part of the current period, so the buyer compensates them for the interest earned since then:
`accrued = 3.5 × (142 days / 180 days) = 2.7611`
Under 30/360, 15-Jul → 7-Dec counts as 142 days, and a half-year counts as 180.

**Clean vs dirty price.**
- The **dirty price** (also called the "full" or "invoice" price) is what you actually pay.
- The **clean price** is the dirty price minus accrued interest. Markets quote the clean price because it doesn't jump on coupon dates.
- Here: clean 101.00 + accrued 2.7611 = **dirty 103.7611**.

**Yield to maturity (YTM)** is the single interest rate that makes the discounted cash flows equal the dirty price. Here YTM = **6.635%**. The bond trades above 100 (at a "premium") because its 7% coupon is more generous than the 6.635% the market now demands.

**Price and yield move in opposite directions.** These are this bond's clean prices at different yields:

| Yield | 6.0% | 6.5% | 7.0% | 7.5% | 8.0% |
|---|---|---|---|---|---|
| Clean price | 102.79 | 101.38 | 99.99 | 98.63 | 97.29 |

The curve is not a straight line: it bends (it is **convex**). Notice that at a 7.0% yield (equal to the coupon) the clean price is 99.99, not exactly 100, because we are between coupon dates. A bond prices at exactly par at its coupon yield **on a coupon date**. That precise statement is invariant I3 in the tests. It makes a good interview point: people often over-generalise "coupon = yield means par".

---

## 3. Market conventions (where engines break)

### 3.1 Day-count conventions: "how long is this period, in years?"
The answer depends on the bond's convention. All seven are in `daycount.py` (Strategy pattern):

| Convention | Rule | Used for |
|---|---|---|
| ACT/360 | actual days ÷ 360 | money markets |
| ACT/365F | actual days ÷ 365 | INR money markets, curve time |
| ACT/ACT-ISDA | days in leap years ÷ 366 + days in other years ÷ 365 | swaps |
| ACT/ACT-ICMA | actual days ÷ (days in the coupon period × frequency) | most government bonds (US Treasuries, Eurobonds) |
| 30/360 (bond basis) | every month counts as 30 days, with specific rules for the 31st | Indian G-secs, US corporates |
| 30E/360 | any 31st becomes 30 | Eurobonds (older) |
| 30E/360-ISDA | month-ends become 30, except a February maturity date | some EUR bonds |

**Why reject "ACT/ACT"?** It could mean ISDA or ICMA, and they give different numbers. Guessing would silently misprice the bond, so the engine returns `UNSUPPORTED_CONVENTION`. The principle is: *never guess with money*.

### 3.2 Coupon schedules
Coupon dates are generated **backward from maturity**: a 15-Jan-2030 maturity with semiannual coupons pays every 15-Jan and 15-Jul. Any irregularity then falls at the front:
- **Short front stub**: the bond is issued mid-period, so the first coupon is smaller.
- **Long front stub**: an explicit `first_coupon_date` more than one period after issue.
- **Back stub**: an explicit `penultimate_coupon_date`, so the *last* period is irregular. The schedule is then generated forward from the issue date.

Each period has **accrual dates**, which are unadjusted and decide how much interest is earned, and a **payment date**, which is rolled to a business day and decides when cash moves. Mixing these up is a classic pricing bug, so the code keeps them separate (see the `Period` dataclass in `schedule.py`).

**End-of-month rule.** A bond maturing 29-Feb-2028 with `end_of_month=true` pays on the last day of each month: 31-Aug, 28-Feb, 31-Aug, … Without the rule it pays on 29-Aug, 28-Feb, 29-Aug, …

**No drift.** Dates are always computed *from the anchor* (`_roll` in `schedule.py`): maturity minus k×6 months. If you stepped iteratively (31-Aug → 28-Feb → 28-Aug), the day of month would drift.

### 3.3 Business days and settlement
- **Business-day conventions** decide where a coupon falling on a weekend or holiday is paid:
  - FOLLOWING: the next business day;
  - MODIFIED_FOLLOWING: the next business day unless that crosses into a new month, in which case the previous one;
  - PRECEDING, MODIFIED_PRECEDING, UNADJUSTED: the mirror images, or no adjustment at all.
- **Settlement lag**: T+1 means the trade settles one *business* day after the trade date. A Friday trade settles on Monday.
- **Calendars** are data, not code: `src/bondengine/data/calendars/IN.json`, plus any JSON file you register. The IN holidays are illustrative (fixed-date national holidays only). Say so if asked: a production system would load the official exchange calendar.

### 3.4 Ex-coupon
In some markets (UK gilts, Australia, Indian SDLs), a bond goes **ex-coupon** a few days before payment, because the registrar has already fixed who receives the coupon. A buyer settling inside that window *doesn't get* the coupon, so:
- the coupon is removed from the buyer's cash flows;
- **accrued interest is negative**: the seller compensates the buyer for the days between settlement and the coupon date.

The test `test_ex_coupon_boundary_is_inclusive` pins the exact boundary day.

### 3.5 Amortizing, callable and premium-redemption bonds
- **Amortizing**: the principal is repaid in pieces. Prices are quoted **per 100 of outstanding face**, so a half-repaid bond at its coupon yield still prices at 100. This is the QuantLib convention, tested in `test_amortizer_prices_per_100_outstanding`.
- **Callable**: the issuer may repay early on call dates, at a call price. **Yield to worst (YTW)** is the lowest yield across every possible redemption date. It is the conservative number for an investor, because the issuer calls exactly when that hurts the holder.
- **Redemption premium**: repays, say, 101.5 instead of 100 at maturity.

---

## 4. The maths, step by step

### 4.1 The pricing formula
```
Dirty(y) = Σ_k  cf_k × (1 + y/f)^(−t_k)
```
- `cf_k` is cash flow k per 100 outstanding face; `f` is coupons per year; `y` is the annual yield.
- `t_k` is the time to payment k **measured in coupon periods**. This is the street/ICMA convention.
- In the kernel it is computed as `exp(−t × log1p(y/f))`. Using `log1p` is more accurate than `log(1 + y/f)` when y is small.

### 4.2 How `t_k` is computed (in `compiler.py`)
- **First cash flow**: the fraction of the current period still to run, `t_1 = f × (yf(whole period) − yf(period start → settlement))`. This is called **E − A**: E is the days in the period, A the days accrued. In the worked example, `t_1 = 2 × (180 − 142)/360 = 0.2111`.
- **Each later regular period**: `t_k = t_{k−1} + 1`.
- **A stub period**: `t_k = t_{k−1} + f × yf(stub)`, a fraction of a period.
- **Unadjusted dates**: discounting uses unadjusted coupon dates (the street convention). A coupon moved from Saturday to Monday is still discounted to Saturday. `test_holiday_moves_payment_but_not_discounting` proves it.

Why E − A and not simply `yf(settlement → next coupon)`? See bug story 11.1. In short, 30/360 is not additive, and only E − A guarantees that "elapsed + remaining = exactly one period".

### 4.3 Solving for yield (`solve_yield` in `kernels.py`)
Given a market price, find y such that `Dirty(y) = price`. There is no closed form, so we iterate:

- **Newton–Raphson**: `y_new = y − (P(y) − target) / P′(y)`. The derivative is analytic:
  `P′(y) = −Σ t_k cf_k (1+y/f)^(−t_k−1) / f`.
  It is computed in the same pass as the price (`price_and_moments`), so each iteration costs one loop.
- **Why "safeguarded"**: Newton can overshoot, for example to y < −f, where `(1+y/f)` goes negative and the price is undefined. We keep a **bracket [lo, hi] that always contains the root**. If a Newton step would leave the bracket, we bisect instead.
  - The bracket starts at `lo = −0.999999·f`.
  - `hi` doubles until `P(hi) < target`, with a cap of 10,000 (1,000,000%).
- **Why it always converges**: with positive cash flows, P(y) is strictly decreasing and convex. Newton on a convex decreasing function converges monotonically once it is on the correct side of the root, and the bracket handles the rest.
  - Measured: **max 7 iterations, mean 4.6**.
- **Stopping rule**: stop when `|P − target| ≤ 1e−12 × target`, then take one final Newton "polish" step. Or stop when the step is below 1e−15 relative.
- **Status codes**: `OK`, `PRICE_OUT_OF_RANGE` (no yield can produce that price), `SOLVER_MAX_ITER`, `BAD_SOLVER_INPUT` (NaN, zero or negative). The kernel never raises an exception (it can't, inside Numba `prange`). It returns a code, and the engine turns that code into the row's status.

### 4.4 Risk measures (`risk_from_yield`)
Let P be the dirty price, with `S1 = Σ t_k cf_k v_k` and `S2 = Σ t_k(t_k+1) cf_k v_k`, where `v_k = (1+y/f)^(−t_k)`:

| Measure | Formula | Meaning |
|---|---|---|
| Macaulay duration | `S1 / (f·P)` (years) | cash-flow-weighted average time to payment |
| Modified duration | `Macaulay / (1 + y/f)` | % price change per 1.00 (100%) change in yield |
| DV01 | `−dP/dy × 0.0001` | price change for a 1 basis point (0.01%) move |
| Convexity | `(d²P/dy²)/P = S2 / (f²·(1+y/f)²·P)` | how much the price/yield curve bends |

Worked example: modified duration 2.683 and dirty price 103.76 give DV01 = 0.02784. Bumping the yield by 1 bp in the engine changes the price by −0.02783. The small difference is the convexity effect. The test `test_i10_analytic_risk_equals_finite_differences` checks this relationship on random bonds.

**Yield elasticity of price** = `−D_mod × y` (here −0.178): a 1% *relative* rise in yield (6.635% → 6.701%) cuts the price by about 0.178%.

### 4.5 Floating-point care
- Accrued and prices are float64. Where money is settled, `settlement.py` uses `Decimal` with explicit ROUND_HALF_UP, because a settlement amount must match to the paisa.
- The auction uses **integer** arithmetic for allotments. A float pro-rata can over-allot by one lot (bug 11.4).
- Tests compare with tolerances that match the problem's conditioning: yield precision ≈ price precision ÷ duration. You can't ask for 1e−15 yield accuracy on a 1-day bond.

---

## 5. Curves and spreads

**Discount curve**: DF(t) is today's value of 1 rupee paid at time t. We store nodes as `(t, log DF(t))` and **interpolate log-linearly**. Why log-linear:
- discount factors stay strictly positive;
- forward rates are piecewise flat (no wild oscillation, unlike cubic splines);
- it is local: moving one quote only changes the curve next to it.

Beyond the last node the zero rate is extrapolated flat.

**Bootstrapping** (`curves.py`): the inputs are par yields ("a bond with coupon c maturing at T prices at exactly 1"). Solve node by node, shortest first:
- `1 = c × Σ α_i DF(τ_i) + DF(T)`;
- all earlier nodes are known, so the only unknown is DF(T);
- the equation is monotone, so **Brent's method** (bracketed and robust) finds the unique root.

`reprice_errors` checks that the curve reprices its own inputs.

**Z-spread**: the constant spread z added to the (continuous) zero curve that reprices the bond:
- `dirty = Σ cf_k × DF(τ_k) × e^(−z τ_k)`;
- it is the market's credit and liquidity premium over the benchmark;
- curve discounting uses τ in ACT/365F years to the actual **payment** date, because the curve discounts real cash.

**G-spread**: YTM minus the benchmark's par yield at the bond's maturity, in the same compounding frequency. It is simpler and less precise.

**Key-rate durations**: bump *one* curve node by 1 bp and see how the price moves. They show *where* on the curve the risk sits. With log-linear interpolation they **sum to the parallel (effective) duration**, an invariant the unit tests check.

**Sample data proof**: `data/sample/quotes.csv` was generated from the sample curves with known spreads (6 bp, 92 bp, 260 bp, …). The engine recovers exactly those numbers. The test `test_sample_spreads_recover_generation_inputs` checks it, and the console table shows 6.00, 92.00, 260.00 and so on.

---

## 6. Price elasticity of demand and the auction

The problem statement asks for "price elasticity of demand". In bond markets this has **two meanings**, and the engine provides both. Mentioning both shows domain depth.

1. **Yield elasticity of price** (section 4.4): a pure-maths property of the bond.
2. **Investor demand elasticity**: how much investors want to buy as the price changes. This matters for a primary-issuance marketplace like Yubi's: *at what price will this new issue fill?*

### The demand model (`demand.py`)
- **Model**: constant elasticity `Q = A × P^(−ε)`. Take logs: `ln Q = ln A − ε ln P`.
- **Fit**: a straight-line fit by **OLS** on (price, quantity) observations such as RFQs or bids. ε > 0 means demand falls as price rises.
- **Standard errors**: **HC1 robust (White)** standard errors. Bid sizes are noisier at some price levels than at others (heteroskedasticity), and plain OLS errors would then be wrong. HC1 is White's estimator with an n/(n−k) small-sample correction.
- **Confidence interval**: a 95% CI from the normal approximation, so we require n ≥ 30 (`MIN_OBSERVATIONS`).
- **Statistical validation**: the demo simulates 300 data sets from a *known* ε = 12 and checks how often the 95% CI contains it. Result: **94.7%**, close to the nominal 95%. That is how you show your uncertainty is honest, not decorative.
- **Use**: `implied_clearing_price` inverts the curve to find the price at which expected demand equals the target issue size, `P* = (A / Q_target)^(1/ε)`.
- **Nothing is hard-coded**: ε is always estimated from the data supplied.

### The uniform-price auction (`auction.py`)
1. Sort bids by yield, lowest first (cheapest funding for the issuer). Ties keep submission order, which keeps the result deterministic.
2. Accept whole bids until the next yield level would overshoot the target.
3. That marginal yield is the **cut-off**. *Everyone* who wins pays the cut-off yield (uniform price).
4. Bids exactly at the cut-off share the remainder **pro-rata in whole lots**, using **largest-remainder rounding**, so the total is exact.

**Invariants**:
- total allotted = min(target, total bid);
- every allotment is an integer between 0 and the bid amount;
- bids below the cut-off are filled in full; bids above it get nothing.

---

## 7. Software architecture

### 7.1 The compile / evaluate split (the central idea)
| | COMPILE (`compiler.py`) | EVALUATE (`kernels.py`, `engine.py`) |
|---|---|---|
| Input | term sheet + settlement date | compiled arrays + market quote |
| Work | dates, calendars, conventions, stubs, accrued | pure arithmetic over arrays |
| Language | Python (branchy, readable) | Numba-compiled machine code |
| How often | once per bond per day (cached) | every tick |
| Speed | ~1,700 bonds/s | ~13,000,000 bonds/s |

**Analogy**: a database compiles a SQL query plan once, then executes it many times. Here the contract is "compiled" into numbers once and evaluated on every market move.

### 7.2 The CSR cash-flow store
All bonds' cash flows are concatenated into flat arrays: `t`, `cf` and `tau`. An `offsets` array says that bond i's flows are `t[offsets[i]:offsets[i+1]]`. This is the **Compressed Sparse Row** layout used for sparse matrices. Why:
- **contiguous memory**: the CPU streams it, with few cache misses;
- **no Python objects** in the hot loop, so Numba can compile it to tight machine code;
- **variable lengths**: a 1-year bond and a 40-year monthly bond (480 flows) live side by side without padding.

### 7.3 Immutable data, typed errors
- `BondSpec`, `CompiledBond`, `MarketSnapshot` and `PricingResult` are all frozen. Immutable objects are safe to share between threads and safe to cache.
- Every failure is a `BondEngineError` subclass with a machine-readable `code`. Loaders catch errors **per row**, so one bad bond never stops a batch. Reason codes go to the CSV, the report and the API (422).
- **Row conservation**: output rows = input rows, every time. It is checked at runtime and fuzzed in tests.

### 7.4 The market snapshot
`build_snapshot` gathers quotes and curves at one point in time:
- it runs the quality gates;
- it de-duplicates deterministically (latest timestamp wins, ties broken by value);
- it bootstraps the curves;
- it computes a **content hash** (`snapshot_id`), so two snapshots with the same content have the same id, whatever order the quotes arrived in.

Results carry this id, so you can always trace "which market data produced this price".

### 7.5 Incremental repricing
`engine.update(snapshot)` diffs the new snapshot against the last one and reprices **only** bonds whose quote changed or whose benchmark curve changed. In the demo:
- a single-quote tick reprices 1 bond;
- an SDL curve tick reprices the 1,048 SDL-linked bonds.

A test proves incremental equals full repricing. It is exact (bitwise) when warm-start is off. With warm-start on, the solver begins from the previous yield and converges in fewer steps, and the result matches to about 1e−13.

### 7.6 Where each design pattern appears
- **Strategy plus registry**: day counters (`daycount.py`). Adding a convention means one class plus a registry entry, and an `assert` makes sure no enum member lacks a strategy.
- **Cache (LRU)**: `CompileCache`, keyed by `(spec_hash, settlement)`.
- **Immutable snapshot and atomic publish**: `engine.py`.
- **Pipeline**: `pipeline.run_files` is shared by the CLI, the demo and the tests, so there is one code path.

---

## 8. Performance: what makes it fast

Measured in Docker (Linux), on an i5-12450H with 12 threads:

| Implementation | Bonds/s | Why |
|---|---|---|
| Pure Python loop | 90 k | interpreter overhead per multiply |
| NumPy vectorised | 0.95 M | C loops, but builds big temporary arrays (memory traffic) |
| Numba, 1 thread | 2.6 M | compiled loop, no temporaries, `log1p`/`exp` per flow |
| Numba, 12 threads | 13.3 M | `prange` over bonds; each bond is independent |

Specific techniques, each with a reason:
- **Numba `@njit(cache=True, nogil=True, fastmath=False)`**:
  - `cache=True` writes compiled code to disk, and the Dockerfile warms it up at build time;
  - `nogil` lets threads run truly in parallel;
  - `fastmath=False` keeps results bit-reproducible.
- **One pass for price and derivatives**: `price_and_moments` returns P, S1 and S2 together, so the solver needs one loop per iteration.
- **Arrays kept writable**: Numba treats read-only arrays as a different type. Mixing them compiled every kernel twice and **doubled JIT time (134 s → 33 s once fixed)**. Immutability is enforced by contract and tests instead (bug 11.5).
- **GC paused during bulk compile**: compiling creates millions of small objects, and Python's cycle collector kept rescanning them. Pausing it during bulk compile made compiling **about 45% faster** (`gc_paused()` in `compiler.py`).
- **Deterministic warm starts**: the coupon rate is a good first guess for the yield; incremental updates start from the previous yield.

**Thread scaling, measured honestly** (Linux): 2.8 M (1 thread), 5.0 M (2), 8.1 M (4), 8.8 M (8), 12.7 M (12). The flat stretch from 4 to 8 reflects the hybrid CPU: 4 performance cores with 8 threads, plus 4 slower efficiency cores. On native Windows, scaling was much flatter (≈2.8 M at 12 threads), likely because of the threading layer and OS scheduling on hybrid cores. Say that you measured it and would profile before claiming more. Honesty about measurements earns points.

**Latency**: one bond priced from a yield takes about 0.94 µs at p50; a yield solve takes 2.8 µs at p50 and 22 µs at p99. These are measured over 20,000 calls with GC paused. The p99 tail is mostly OS scheduling noise.

---

## 9. Determinism and concurrency

### Why the output is bit-identical
1. **`fastmath=False`**: the compiler may not reorder floating-point operations. Float addition is not associative: (a+b)+c can differ from a+(b+c) in the last bit.
2. **Parallel across bonds, never inside a sum**: each bond's sum runs sequentially in one thread. Changing the thread count changes *which thread* handles a bond, never *the order of additions*.
3. **No hidden randomness**: synthetic data uses explicit seeds; nothing depends on dict ordering of hashed objects or on wall-clock time; quote de-duplication has a deterministic tie-break.

**Proof**: `tests/determinism` hashes all outputs across 1, 2 and 12 threads, cold and warm caches, reversed input order, and two separate processes with different `PYTHONHASHSEED` values. They are byte-identical.

### Why this matters in finance
Reproducibility is an audit requirement. If a regulator or client asks "why was this bond priced at 101.37 at 10:32?", you must be able to re-run it and get exactly the same number. `audit.json` records input file hashes, package versions and the git commit for that reason.

### The concurrency model: single writer, many readers
- The writer builds a **complete new** `PricingResult` (immutable), then publishes it by **one reference assignment**. In CPython that assignment is atomic.
- Readers do `r = engine.result` once and get a consistent snapshot: never half old rows and half new. They take no lock.
- Writers are serialised with a lock (`_price_locked`), so two updates can't interleave.
- **Test**: four reader threads hammer the engine while it publishes 12 updates. Every result they see must have dirty = clean + accrued on every row and belong to a known snapshot.

**Why not locks everywhere?** Readers would block during a long reprice. Copy-on-write publication gives readers zero waiting, at the cost of briefly holding two result copies in memory.

---

## 10. Testing strategy

239 automated tests in six suites. **The philosophy**: hand-written examples catch the bugs you thought of; property tests and fuzzing catch the ones you didn't.

| Suite | Technique | Example |
|---|---|---|
| `unit/` | classic examples per module | exact 30/360 day counts; API returns 422 with a code |
| `property/` | **Hypothesis** generates random valid bonds (every convention, stub, EOM, amortization, call) and checks invariants | "price is strictly decreasing and convex in yield" on 150 random bonds per run |
| `parity/` | compare against **QuantLib** on random bonds | schedules, coupons, accrued, clean price, yield, day counts |
| `edge/` | hand-picked corners, each with an independently derived answer | 1 day to maturity, 40-year monthly against the closed-form annuity formula |
| `adversarial/` | fuzz files and API payloads with garbage | no crash, no lost row, no HTTP 500 |
| `determinism/` | hash outputs across threads, processes and orders | byte-identical |

**Hypothesis in one sentence**: you describe the *shape* of valid inputs, and it generates hundreds of them. When a test fails, it **shrinks** the input to the smallest failing example, which is how the ICMA bug (11.2) was found. Runs are derandomized in CI for reproducibility; `HYPOTHESIS_PROFILE=thorough` runs 10× more cases.

**Why QuantLib parity is powerful**: QuantLib is independent, industry-standard code. Agreement to 1e−11 on random bonds is very strong evidence that both implementations are correct. When they disagreed, it found a real conceptual issue (11.1).

The parity test documents its **domain** honestly: unadjusted payment dates, and schedule anchors on days ≤ 27. In that domain both libraries implement *the same* convention. Outside it they implement *different, equally legitimate* conventions:
- QuantLib discounts to adjusted payment dates;
- QuantLib generates back-stub schedules backward, while ours goes forward from issue.

**Runtime invariants**: tests prove correctness on random data, and `invariants.py` re-checks nine cheap invariants on **every production run**. A violation on live data is reported (and the CLI exits non-zero) instead of being silently published.

---

## 11. Bugs the tests caught (your best interview stories)

Interviewers love "tell me about a bug you found". These are real, and each shows a different skill.

### 11.1 30/360 is not additive: the E − A fix (found by QuantLib parity)
- **Symptom**: QuantLib and our engine disagreed on the yield of a 30/360 bond settling on 31-Oct.
- **Cause**: 30/360 day counts aren't additive. Under bond basis, Feb-28 → Mar-31 is 33 days and Mar-31 → Apr-30 is 30 days, but Feb-28 → Apr-30 is 62 days, not 63. So "accrued fraction + remaining fraction" was not exactly one period.
- **Fix**: compute the remaining fraction as **E − A**, the whole period minus the accrued part. That is the SIFMA convention, and it guarantees the two pieces add up to exactly one period.
- **Lesson**: an independent reference implementation finds *conceptual* bugs that self-consistent tests cannot.

### 11.2 ICMA long back stub (found by Hypothesis)
- **Symptom**: a `ValueError` on a random bond whose last coupon period was several years long, with settlement *inside* that period, two notional periods in.
- **Cause**: the ICMA algorithm (ported from QuantLib) assumed the start date lies within the first notional reference period. QuantLib simply rejects this case.
- **Fix**: roll the reference period forward, in whole notional periods, until it contains the start date (`daycount.py`, the `if d1 >= re_:` block). A regression test is in `test_daycount.py`.
- **Lesson**: property-based testing explores combinations nobody would write by hand.

### 11.3 A solver that never stopped (tolerance below rounding noise)
- **Symptom**: the solver sometimes ran to its iteration limit on perfectly normal bonds.
- **Cause**: the price tolerance was 4e−16 relative, below float64 rounding noise for a sum of many terms. The price could never get "close enough".
- **Fix**: a 1e−12 relative price tolerance, plus one final Newton polish step for full precision.
- **Lesson**: know the limits of floating point; set tolerances by conditioning, not wishful thinking.

### 11.4 Auction over-allotment by rounding
- **Cause**: pro-rata allocation with floats, followed by rounding, can sum to target ± 1 lot.
- **Fix**: exact integer `divmod` plus largest-remainder distribution. A property test now checks that the total equals the target exactly.

### 11.5 JIT warm-up of 134 seconds
- **Cause**: arrays marked read-only (for safety) are a *different type* to Numba, so every kernel compiled twice, once per type.
- **Fix**: keep arrays writable, and enforce immutability by contract plus a test that the result arrays are read-only. Warm-up dropped to 33 s cold and 3 s cached, and to 13 s inside Docker.
- **Lesson**: a safety measure can carry a hidden performance cost. Measure, then choose where to enforce the guarantee.

### 11.6 YTW wobble in the last bit
- **Cause**: yield-to-worst re-solved the maturity yield instead of reusing it, returning 0.14999999999999997 instead of 0.15. That made YTW > YTM by 1e−17 and broke the YTW ≤ YTM invariant.
- **Fix**: pass the known YTM in.
- **Lesson**: never recompute a value you already have; recomputation is a source of inconsistency.

### 11.7 A test that took 73 seconds (GIL starvation)
- **Cause**: in the concurrency test, four reader threads spinning in tight loops starved the writer thread of the GIL.
- **Fix**: readers sleep 0.5 ms per iteration.
- **Lesson**: a test harness can create load patterns that real systems would never produce.

---

## 12. Trade-offs and scaling 10×

### Trade-offs to defend
| Decision | Benefit | Cost | Why it's right here |
|---|---|---|---|
| Compile/evaluate split | microsecond evaluation | ~1.3 KB of arrays per bond; a compile step | contracts change daily, quotes change every second |
| Numba (not C++/Rust) | near-C speed, stays in Python, one codebase | JIT warm-up; a subset of Python | warm-up is paid at image build; easy to read and test |
| `fastmath=False` | bit-reproducible | gives up some SIMD reordering | finance needs auditability |
| Reject ambiguous conventions | never silently wrong | more rejections | a wrong price is worse than no price |
| Street/ICMA unadjusted discounting | matches how desks quote yields | differs from QuantLib's default by tiny amounts | documented; parity domain stated |
| Immutable results, atomic swap | lock-free readers, consistency | two copies in memory during publish | memory is cheap; torn reads are not |
| Python compile step | readable convention logic | ~1,700 bonds/s | runs once a day; parallelisable |

### What breaks first at 10× (2.5 M bonds)
1. **Compile time**: 2.5 M ÷ 1,700/s ≈ 24 minutes cold. Remedies:
   - a process pool (compile is embarrassingly parallel by bond);
   - persist the compiled CSR store to disk (memory-mapped Arrow or NumPy files);
   - recompile only bonds whose settlement date rolled or whose term sheet changed (the `spec_hash` tells you).
2. **Snapshot diff per tick**: `build_snapshot` and the diff walk all quotes in Python (~7 ms at 5,000 bonds; ~3.5 s at 2.5 M). Remedy: an event-sourced quote store where each tick marks just its bond "dirty", so the engine reprices the dirty set, O(changes) instead of O(universe).
3. **Memory bandwidth and cores**: one machine streams ~13 M bonds/s, so 2.5 M bonds take ~0.2 s per full reprice. That is still fine for one machine. Beyond it, **shard by benchmark curve** across processes or machines, since curve ticks only affect bonds linked to that curve.
4. **Single writer**: one writer per shard; readers aggregate.
5. **Report and CSV writing**: switch to Parquet and stream results.

---

## 13. Live-change drills: where you would edit the code

Interviewers may say "now support X". Know where each change goes:

| Request | Where | How |
|---|---|---|
| New day count (e.g. ACT/364) | `conventions.py` (enum + parser alias), `daycount.py` (new class + registry) | the registry `assert` forces you to add the strategy; add a unit test plus a QuantLib parity case |
| New holiday calendar | drop a JSON file, `register_calendar_file(path)` | no code change: calendars are data |
| T+2 settlement | the `settlement_lag` column | already supported |
| Quotes as dirty prices | `marketdata.QUOTE_TYPES` + `engine._compute` | add `"dirty_price"`: target = mid, no accrued added |
| Quotes as spreads (Z-spread) | `engine._compute` | price = `curve_dirty(z)`, then solve for yield |
| Floating-rate notes | new compile path | coupons depend on a projected index curve: compile produces fixings, evaluation projects forwards. The kernel and CSR store stay the same |
| Sinking funds or puts | `cashflows.py` / `compiler.py` workouts | puts are the mirror of calls: yield to best for the holder |
| A new risk measure | `kernels.py` + `engine.FLOAT_COLUMNS` | add to `risk_from_yield`; the CSV, report and API pick it up automatically |
| Compounding other than periodic | `kernels.dirty_from_yield` | e.g. continuous: `exp(−y × t_years)` |
| Make it faster | profile first | compile pool; float32 screening; GPU (`numba.cuda`) for huge universes |

---

## 14. Question bank with answers

### Domain
**Q: What's the difference between clean and dirty price? Why quote clean?**
Dirty = clean + accrued; it is what you actually pay. The clean price doesn't jump on coupon dates (the dirty price drops by the coupon on the payment date), so it reflects true value changes and is comparable across days.

**Q: Why does price fall when yield rises?**
The cash flows are fixed. A higher discount rate makes each future rupee worth less today. Mathematically, P(y) is a sum of terms each decreasing in y.

**Q: What is duration, intuitively?**
Macaulay duration is the weighted-average time until you get your money back, weighted by present value. Modified duration is the price sensitivity: 2.68 means a 1% yield rise costs about 2.68% of the price.

**Q: Why convexity?**
Duration is a straight-line approximation. Convexity measures the curve's bend. For normal bonds it is positive: prices rise more when yields fall than they drop when yields rise. That benefits the holder.

**Q: What is a stub and why does ACT/ACT-ICMA need reference periods?**
A stub is an irregular first or last period. ICMA measures time as "fraction of a coupon period", so for a stub it needs to know what a *regular* period would have been: the notional reference period.

**Q: When does a bond price at exactly par?**
When its yield equals its coupon rate **and** settlement is on a coupon date with regular periods. Between coupon dates, compounding of the accrued portion makes it slightly different (99.99 in our example).

**Q: Z-spread vs G-spread?**
- G-spread: YTM minus the benchmark yield at the same maturity. One number vs one point on the curve; simple.
- Z-spread: a constant spread over the whole zero curve that reprices every cash flow. More precise, because each cash flow is discounted at its own maturity's rate.

**Q: What is yield to worst?**
The lowest yield over every possible redemption date (calls and maturity). An issuer calls when that is bad for you, so YTW is the conservative yield to expect.

**Q: Why might accrued interest be negative?**
Inside the ex-coupon window. The buyer won't receive the next coupon, so the seller pays the buyer for the days from settlement to the coupon date.

### Numerics
**Q: Why Newton's method? What if it fails?**
Quadratic convergence (4–7 iterations), with an analytic derivative available in the same pass. It is safeguarded by a bracket that always contains the root, with bisection fallback, so it can't diverge. If no yield can produce the price, the status is `PRICE_OUT_OF_RANGE`, never an exception or a wrong number.

**Q: How do you know the yield is accurate?**
Invariant I4 re-prices at the solved yield and checks it matches to 1e−11 relative. The yield tolerance scales with 1/duration, which is the honest conditioning bound.

**Q: Why `log1p`?**
For small `y/f`, `log(1 + x)` loses digits, because 1 + x rounds. `log1p(x)` computes it accurately.

**Q: Why Decimal for settlement amounts but float for pricing?**
Pricing is analysis: float64 gives about 16 significant digits, far beyond market precision, and it is fast. Settlement is money changing hands: it must round exactly per the rule (half-up to the paisa) and be reproducible to the last digit, which Decimal guarantees.

### Engineering
**Q: Why Numba instead of C++ or Rust?**
It gives C-like speed for numeric loops while keeping one Python codebase that is easy to test (Hypothesis, QuantLib bindings) and to read. The cost (JIT warm-up) is paid at Docker build. If we needed sub-microsecond tick-to-trade, I'd consider Rust for the evaluate layer, and the CSR store would port directly.

**Q: Why not just vectorise with NumPy?**
NumPy is 14× slower here: it creates large temporary arrays (memory traffic) and can't easily handle variable-length cash flows per bond without padding. Numba loops over the CSR store with no temporaries.

**Q: How do you guarantee determinism with multithreading?**
Parallelism is across bonds only; each bond's sum is sequential in one thread; fastmath is off. The thread count changes scheduling, never the order of arithmetic. It is proven by hashing outputs across thread counts and processes.

**Q: How do readers avoid seeing half-updated results without locks?**
Results are immutable and published by a single atomic reference swap. A reader grabs one reference and keeps a consistent object.

**Q: What happens with a garbage row in the input?**
That row gets a reason code (`INVALID_TERM_SHEET`, `MALFORMED`, …). Everything else prices normally, and the output always has one row per input. Fuzz tests feed random garbage and check there is no crash and no lost row.

**Q: How do you avoid overfitting to the sample data?**
The sample is only a demo. The tests generate thousands of random bonds (Hypothesis) and a seeded 5,000-bond synthetic universe with *hidden* true spreads, which the engine recovers to 0.0004 bp. Nothing is a lookup table: conventions are algorithms and calendars are data files.

**Q: How is the build reproducible?**
- Docker base images pinned by digest;
- `uv.lock` with exact versions and hashes, installed with `--frozen`;
- seeded randomness;
- `audit.json` records input hashes, versions and the commit.

**Q: How would you deploy this?**
The same image runs `serve` (FastAPI) behind a load balancer, with stateless instances. For a streaming desk: a long-running engine per curve shard, consuming a quote stream and publishing results to a cache or bus.

**Q: What are you most proud of / what would you improve?**
- Proud of: the E − A discovery via QuantLib parity, and determinism by construction.
- Would improve:
  - a parallel compile step;
  - an event-driven quote store for O(changes) ticks;
  - official exchange holiday calendars;
  - floating-rate notes.

### Testing
**Q: What's property-based testing and why use it here?**
You state rules that must hold for *all* inputs (price decreases with yield; dirty = clean + accrued). The tool generates hundreds of random valid bonds and shrinks any failure to a minimal example. Bond conventions have combinatorially many cases (7 day counts × 5 BDCs × stubs × EOM × ex-coupon …), far more than you can hand-write.

**Q: How do you know your tests aren't just testing your own assumptions?**
Three independent checks:
- QuantLib, independent code;
- closed-form formulas, e.g. the annuity formula in the 40-year edge test, and an `fsum` re-computation in I5;
- recovery of hidden truth from synthetic data.

---

## 15. File map and glossary

### Where to look
| Question | File |
|---|---|
| How is a bond described? | `src/bondengine/termsheet.py` (`BondSpec`) |
| How are coupon dates generated? | `schedule.py` |
| How are coupons and principal computed? | `cashflows.py` |
| How is the settlement-date view built? | `compiler.py` (`compile_bond`) |
| Where is the actual maths? | `kernels.py` |
| How does a whole universe get priced? | `engine.py` |
| Quotes and data quality | `marketdata.py`, `io.py` |
| Curves and spreads | `curves.py`, `spreads.py` |
| Demand and auction | `demand.py`, `auction.py` |
| Entry points | `cli.py`, `api.py`, `demo.py` |
| Tests | `tests/` (see the README table) |

### Glossary
- **Basis point (bp)**: 0.01%.
- **Accrued interest**: the coupon earned by the seller since the last payment.
- **Clean / dirty price**: quoted price without / with accrued interest.
- **Coupon**: a periodic interest payment.
- **Convexity**: curvature of price vs yield.
- **CSR**: Compressed Sparse Row, flat arrays plus offsets.
- **Day count**: the rule for converting dates into a year fraction.
- **DV01**: price change for a 1 bp yield change.
- **Duration (Macaulay / modified)**: average time to cash (years) / price sensitivity.
- **E − A**: days in the period minus days accrued; the remaining fraction.
- **EOM**: end-of-month roll rule.
- **Ex-coupon**: a window before payment in which the buyer doesn't receive the coupon.
- **G-spread / Z-spread**: yield over the benchmark at one point / over the whole zero curve.
- **HC1**: heteroskedasticity-robust standard errors (White, with a small-sample correction).
- **JIT**: just-in-time compilation (Numba compiles Python to machine code).
- **Par**: price 100.
- **Settlement (T+n)**: the date cash and bond actually change hands.
- **Stub**: an irregular coupon period.
- **YTM / YTW**: yield to maturity / yield to worst.
