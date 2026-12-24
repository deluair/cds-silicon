![cds-silicon header](assets/header.jpg)

# cds-silicon

**Piecewise-Constant Credit Default Swap (CDS) Hazard-Curve Bootstrap, Exact Continuous-Time Protection & Accrual-on-Default Pricing, Upfront/Running Spread Conversion, Full Risk Ladder (CS01, Bucketed CS01, IR01, Recovery01, JTD), and Unilateral Portfolio CVA — Raw Apple Silicon ARM64 + NEON Machine Code.**

`dist/cds_arm64` is a **16,752-byte standalone ad-hoc codesigned ARM64 Mach-O executable** emitted directly from Python (`emitter/build_cds_arm64.py`) with **zero `libc`/`libm` imports** (`otool -L` empty, `nm -u` empty `rc=0`) and **808 NEON vector instructions** (`2,422` total instructions). On Apple M5 Max, it evaluates **15,687 real daily/rating/recovery credit curves** built from par-bootstrapped Federal Reserve H.15 Treasury curves (9 CMT series) and ICE BofA US Corporate/High-Yield OAS term structures (fetched locally from FRED) in **21.35 ms** (**734,814 curves/s**, **1.36 µs/curve**, Entity-Grouped) and **26.38 ms** (**594,700 curves/s**, **1.68 µs/curve**, Chronological Interleaved):
- **vs 100% Matched 4-Wide NEON-C (`cds_c_simd`, `-O3 -mcpu=native`, 50,696 B):** **1.03×** (Entity-Grouped: `21.35 ms` vs `22.07 ms`) and **1.03×** (Chronological Interleaved: `26.38 ms` vs `27.06 ms`) in a **3.0× smaller** zero-`libc` binary.
- **vs Scalar C (`cds_c`, `-O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize`, `libm exp`, 34,088 B):** **2.60×** (Entity-Grouped: `21.35 ms` vs `55.56 ms`) and **2.11×** (Chronological Interleaved: `26.38 ms` vs `55.63 ms`).
- **vs Pure-Python Reference (extrapolated from `200` stratified curves across all ratings & recoveries, `531.5 µs/curve`):** **~390.6×** (Entity-Grouped) and **~316.1×** (Chronological Interleaved).

Every quoted par spread across all 15,687 real curves is reproduced to **≤ 1.07 × 10⁻¹⁵** residual, and every Treasury semi-annual par bond (`1Y, 2Y, 3Y, 5Y, 7Y, 10Y`) reprices to **`100.000000`** (`≤ 7.11 × 10⁻¹⁴` error).

![cds-silicon empirical grid and benchmarks](assets/cds_benchmark.png)

---

## Key Verified Receipts (`Apple M5 Max`, `2026-12-24`)

| Metric | Value | Source Receipt |
|---|---|---|
| Standalone Binary (`dist/cds_arm64`) | **16,752 bytes** (`2,422` insns, `808` NEON ops, `0` dylibs, `0` undefs, `0` `x18`/`udf`/`sp`/`xzr` defects) | `results/benchmarks.json` |
| Expanded Direct Math Probe (`_exp_4d`, `N=4,096`, `[-745.13, +709.7827]`) | **≤ 1.0 ULP** vs 70-digit `mpmath` (`exp(-0.29987) = 1.0 ULP`; `exp(710)` overflows naturally to `+Inf` → exit `12`) | `results/benchmarks.json` |
| Expanded Direct Math Probe (`_ln_2d`, `N=4,096`, `[5e-324, 1.79769e+308]`) | **≤ 2.0 ULP** vs 70-digit `mpmath` (`ln(0.77988) = 1.0 ULP`, `ln(5e-324) = -744.4400719213812` exact) | `results/benchmarks.json` |
| Internal Analytic Validation Fixtures (4 locally constructed curves) | **≤ 2.01 × 10⁻¹⁶** par-spread residual vs true 70-digit `mpmath` (no binary64 pre-rounding) | `results/benchmarks.json` |
| Treasury Par-to-Zero Discount Bootstrap (9 H.15 CMT series) | **10Y par bond = `100.000000`** (max error **`7.11 × 10⁻¹⁴`** across all `1Y..10Y` tenors & all 747 days) | `results/benchmarks.json` |
| Empirical Panel Size (Real FRED Inputs, Zero Mock Data) | **15,687 curves** (`747` trading days `2023-12-26..2026-12-22` × `7` ratings × `3` recoveries) | `results/empirical_summary.json` |
| Max Par-Spread Residual (All 15,687 Real Curves) | **1.07 × 10⁻¹⁵** (90× tighter than `1e-13` gate) | `results/benchmarks.json` |
| Full Panel (`N = 15,687`, Entity-Grouped) | **21.35 ms** (`cds_arm64`) vs **22.07 ms** (matched 4-wide `cds_c_simd`) vs **55.56 ms** (scalar `cds_c`) | `results/benchmarks.json` |
| Speedup (`N = 15,687`, Entity-Grouped) | **1.03× vs Matched 4-wide NEON-C** · **2.60× vs Scalar C** · **~390.6× vs Python Ref** *(200-curve extrapolation)* | `results/benchmarks.json` |
| Speedup (`N = 15,687`, Chronological Interleaved) | **1.03× vs Matched 4-wide NEON-C** (`26.38 ms` vs `27.06 ms`) · **2.11× vs Scalar C** (`55.63 ms`) · **~316.1× vs Python** | `results/benchmarks.json` |

---

## Exact Piecewise-Constant CDS Mathematics

On the merged 41-interval grid $[t_{j-1}, t_j]$ combining the 9 Federal Reserve H.15 Treasury knots (`1M, 3M, 6M, 1Y, 2Y, 3Y, 5Y, 7Y, 10Y`), quarterly IMM coupon payment dates (`0.25Y`), and standard CDS pillars (`1Y, 3Y, 5Y, 7Y, 10Y`), the instantaneous forward discount rate $r(t) = r_j$ and forward default intensity $\lambda(t) = \lambda_{k(j)}$ are piecewise constant on every sub-interval of length $\Delta = t_j - t_{j-1}$ with accrued offset $a_j = t_{j-1} - T_{m-1}$ (`acc[j] == 0` on `40/41 = 97.6%` of intervals; only `[1/12, 0.25]` has `acc = 1/12`).

Let $P_0 = D(t_{j-1})S(t_{j-1})$, $u = (r_j + \lambda_j)\Delta$, $E = e^{-u}$, $P_1 = P_0 E$, and define the three dimensionless analytic integration kernels:

$$\phi_1(u) = \frac{1 - e^{-u}}{u}, \qquad \psi(u) = \frac{\phi_1(u) - e^{-u}}{u}, \qquad \chi(u) = \frac{2\psi(u) - e^{-u}}{u}$$

For $|u| < 0.05$ (`92.8%` of all empirical curve-intervals and `49.7%` of distressed CCC intervals), the kernels are evaluated via Estrin Taylor polynomials (degree 7 for $\phi_1$ with verified `≤ 2.0 ULP` vs 70-digit `mpmath`, degree 6 for $\psi$, degree 4 for Newton-derivative $\chi$, and $E = 1 - u\phi_1$, eliminating catastrophic cancellation as $r + \lambda \to 0$); for $|u| \ge 0.05$, they use exact closed-form division backed by split-$k$ Cody-Waite `_exp_4d` (unclamped above $\ln(\text{DBL\_MAX})$ so overflow naturally yields `+Inf` and triggers deterministic `EXIT_NONFINITE_OUT = 12`).

1. **Protection Leg (exact continuous-time integral):**
   $$\text{ProtPV}(T_k) = (1 - R) \sum_{j: t_j \le T_k} \lambda_j \Delta_j P_{j-1} \phi_1(u_j)$$
2. **Risky PV01 (Fee Leg + Exact Analytic Accrual-on-Default):**
   $$\text{RPV01}(T_k) = \sum_{j: t_j \le T_k} \Big[\text{pay\_dt}_j P_j + \lambda_j \Delta_j P_{j-1}\big(a_j \phi_1(u_j) + \Delta_j \psi(u_j)\big)\Big]$$
3. **Safeguarded Analytic Newton-Raphson Bootstrap & No-Arbitrage Rejection:**
   Within pillar $k$, $\partial P/\partial \lambda_k = -\tau P$ where $\tau = t - T_{k-1}$, yielding exact analytic derivatives $\partial \text{Prot}/\partial\lambda_k$ and $\partial \text{RPV01}/\partial\lambda_k$ in one pass. Safeguarded Newton-Raphson (up to 40 iterations, bisecting whenever the Newton step leaves `(lo, hi)` or `df <= 1e-18`) stops when $|f_k| < 10^{-15}$ **or** bracket width `hi - lo < 1e-15`, with a post-loop fallback verifying $|f_k| \le 10^{-12}$ (exiting `EXIT_NO_CONVERGE = 15` otherwise). Across the stratified 200-curve diagnostic on the real panel, convergence took **`3` min / `3.84` mean / `5` max** iterations (`results/benchmarks.json`). Curves requiring negative forward intensity ($f_k(0) > 10^{-15}$) are rejected deterministically with `EXIT_NEG_HAZARD = 14`.
4. **Upfront, Risk Ladder, JTD & Unilateral CVA (unit notional scaled by $N$):**
   - **Clean Upfront (Full-Curve Bootstrapped):** $\text{Upfront} = \text{ProtPV}(T^*) - c_{\text{std}} \cdot \text{RPV01}(T^*)$ (`100 bp` IG / `500 bp` HY)
   - **Parallel CS01:** $+1\text{ bp}$ parallel shift to all quoted par spreads with full curve re-bootstrap
   - **Bucketed CS01:** $+1\text{ bp}$ shift to each pillar $m$ individually, reusing exact prefix $[0..m-1]$
   - **Sticky-Spread IR01 & Recovery01:** $+1\text{ bp}$ parallel shift to discount forwards $r_j$ and $+1\%$ shift to $R$ with full re-bootstrap keeping quoted par spreads fixed
   - **Protection-Buyer JTD:** $N \cdot ((1 - R) - \text{Upfront})$
   - **Unilateral Portfolio CVA:** $N (1 - R) \sum_{j=0}^{K-1} E_{\text{mid},j} \cdot I_{\text{prot},j}$ on a 10Y humped positive exposure profile ($E_{\text{mid},j} = 0.10 \sin(\pi t_{\text{mid},j}/10)$)

---

## Primary Data Provenance, Par Bootstrap & Licensing

All **22 actively used** FRED series are pinned by SHA-256, byte count, row counts, URL, and date/value metadata in `data/manifest.json`:

- **Discount Curve (9 public-domain Federal Reserve Board H.15 CMT series, tracked in git under `data/raw/DGS*.csv`):** `DGS1MO`, `DGS3MO`, `DGS6MO`, `DGS1`, `DGS2`, `DGS3`, `DGS5`, `DGS7`, `DGS10`. Short maturities (`1M, 3M, 6M`) map via semi-annual bond-equivalent zero discount $D(T) = (1 + y(T)/2)^{-2T}$; coupon maturities (`1Y, 2Y, 3Y, 5Y, 7Y, 10Y`) undergo an **exact semi-annual par-yield-to-zero-coupon Newton bootstrap** solving for the constant forward rate $f_k$ on each segment $(T_{k-1}, T_k]$ so every par Treasury (`1Y..10Y`) reprices to **`100.000000`** (`max error = 7.11e-14` across all 747 days).
- **Credit Term Structures (13 ICE Data Indices LLC BofA OAS series via FRED — NOT redistributed in git):** Rating-tier OAS (`BAMLC0A1CAAA`, `BAMLC0A2CAA`, `BAMLC0A3CA`, `BAMLC0A4CBBB`, `BAMLH0A1HYBB`, `BAMLH0A2HYB`, `BAMLH0A3HYC`) and US Corporate maturity-bucket OAS (`BAMLC1A0C13Y`, `BAMLC2A0C35Y`, `BAMLC3A0C57Y`, `BAMLC4A0C710Y`, `BAMLC7A0C1015Y`, `BAMLC8A0C15PY`). Because FRED's ICE BofA license requires prior written permission from ICE Data Indices LLC to redistribute raw data files, all 13 `BAML*.csv` files are gitignored and **no raw daily ICE spread histories** are stored in `results/empirical_summary.json` (which retains only our own derived CDS model summary statistics and latest-date cross-section model outputs). Users fetch the 13 CSVs directly from FRED on demand with `python3 scripts/fetch_data.py --download`, which verifies every file against the committed SHA-256 pins in `data/manifest.json` without overwriting pins.

> **Explicit OAS-to-CDS Proxy & Fixture Disclosure:** Direct single-name Markit/ICE CDS par-spread feeds are proprietary. Here, FRED ICE BofA US Corporate & High-Yield OAS indices are mapped transparently into 1Y/3Y/5Y/7Y/10Y par-spread curves (proportional scaling when headline OAS ≤ 5Y corporate OAS; additive slope differential when headline OAS > 5Y corporate OAS) across 747 common trading days (`2023-12-26` to `2026-12-22`) × 7 ratings × 3 recovery rates (`20%/40%/60%`) = `15,687` curves. The four deterministic validation cases (`Analytic_Flat_100bp_IG`, `Analytic_Sloping_IG`, `Analytic_Distressed_HY`, `Analytic_ZeroRate_TaylorLimit`) are **locally constructed internal analytic validation fixtures** verified directly against 70-digit `mpmath` (not official ISDA C++ library test-grid CSVs).

---

## Derived Empirical Credit-Curve & Risk Results (`2026-12-22`, `$10M` Notional, `R = 40%`)

| Tier | Std Cpn | λ₅Y (%/yr) | S(5Y) | RPV01₅Y | 5Y Upfront | Parallel CS01 | IR01 | Sticky Rec01 | Buyer JTD | Unilateral CVA | 10Y Upfront |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **AAA** | 100 bp | 1.016% | 96.04% | 4.3456 | −2.260 pts | $4,433.1 | +$56.7 | +$65.0 | $6.226M | $29,776 | −3.112 pts |
| **AA** | 100 bp | 1.442% | 94.43% | 4.3149 | −1.381 pts | $4,367.7 | +$34.5 | +$56.2 | $6.138M | $41,533 | −1.238 pts |
| **A** | 100 bp | 1.698% | 93.48% | 4.2967 | −0.859 pts | $4,328.8 | +$21.5 | +$41.1 | $6.086M | $48,410 | −0.142 pts |
| **BBB** | 100 bp | 2.464% | 90.25% | 4.2288 | +0.930 pts | $4,190.7 | −$23.1 | −$69.3 | $5.907M | $67,723 | +3.077 pts |
| **BB** | 500 bp | 3.956% | 83.80% | 4.0850 | −11.806 pts | $4,539.3 | +$288.9 | +$1,555.0 | $7.181M | $101,032 | −17.923 pts |
| **B** | 500 bp | 7.108% | 71.66% | 3.8026 | −3.841 pts | $3,945.4 | +$91.2 | +$950.9 | $6.384M | $157,051 | −4.692 pts |
| **CCC** | 500 bp | 22.964% | 32.66% | 2.7354 | +23.004 pts | $1,988.6 | −$466.5 | −$16,754.0 | $3.700M | $265,688 | +29.385 pts |

- **Equal-Weight 7-Tier Portfolio (`$70M` total notional on `2026-12-22`):** Parallel CS01 = **$27,794/bp**, Net IR01 = **+$3.21/bp** (positive and negative upfront coupons nearly offset), Aggregate Buyer JTD = **$41.62M**, Unilateral CVA = **$711,213**.
- **2023–2026 Panel Extremes (`R = 40%`, `results/empirical_summary.json`):** `AAA` (`1.24%`, `2025-04-07`), `A` (`2.16%`, `2025-04-08`), `BBB` (`3.03%`, `2025-04-09`), `BB` (`5.68%`, `2025-04-08`), and `B` (`8.70%`, `2025-04-07`) all reached their 3-year 5Y hazard highs during the April 2025 credit widening, whereas `AA` peaked later at **`1.61%`** on `2026-12-15` and distressed `CCC` peaked at **`24.43%`** on `2026-11-25` (5Y survival compressed to **32.66%** on `2026-12-22`, ranging from **43.3%** at `R=20%` down to **18.5%** at `R=60%`).

---

## Matched Hardware Benchmarks (`Apple M5 Max`, `CNTVCT_EL0` Median of 9 Runs)

All three binaries consume the exact same SoA `CDSI0001` binary file and execute identical pre-touch, timer boundaries (`ISB + CNTVCT_EL0`), Newton-Raphson tolerances, and full risk/CVA ladders. `cds_c_simd` implements the **exact same 4-wide algorithm** as `cds_arm64` (degree 7/6/4 Estrin Taylor, all-big `|u| >= 0.05` skip-Taylor branch, `acc == 0` fast branch, dedicated `lam=0` / `lam=MAX` kernels, value-only CVA `phi1` loop, and inline Cody-Waite `exp_4d`/`ln_2d`), compiled with `clang -O3 -mcpu=native`. `cds_c` is the scalar control compiled with `clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize -lm` using `libm exp`.

| Curves (`N`) | Layout | `cds_c` (Scalar `-O3 -fno-vec`, `libm`) | `cds_c_simd` (Matched 4-Wide NEON `-O3`) | `cds_arm64` (Raw 4-Wide ARM64+NEON) | Throughput (`cds_arm64`) | vs Scalar C | vs Matched NEON-C | Max Residual |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `1,000` | Entity-grouped | 3.61 ms | 1.39 ms | **1.35 ms** | 741,404 /s | **2.68×** | **1.03×** | 5.20e-18 |
| `4,000` | Entity-grouped | 14.04 ms | 5.38 ms | **5.19 ms** | 771,010 /s | **2.71×** | **1.04×** | 7.22e-16 |
| `10,000` | Entity-grouped | 35.09 ms | 13.67 ms | **13.17 ms** | 759,414 /s | **2.67×** | **1.04×** | 1.05e-15 |
| `15,687` | Entity-grouped | 55.56 ms | 22.07 ms | **21.35 ms** | 734,814 /s | **2.60×** | **1.03×** | 1.07e-15 |
| `15,687` | Chronological interleaved | 55.63 ms | 27.06 ms | **26.38 ms** | 594,700 /s | **2.11×** | **1.03×** | 1.07e-15 |

### Codegen Comparison on Identical 4-Wide Algorithms (`cds_arm64` vs `cds_c_simd`)
- **Apples-to-Apples Whole-Binary Footprint & Register Pressure:** On the exact same 4-wide algorithm, `clang -O3 -mcpu=native` emits **4,209 instructions (`50,696 B`)** with **430 `[sp]` `Q`-register stack load/store ops**, whereas `dist/cds_arm64` emits **2,422 instructions (`16,752 B`)** with **8 `[sp]` `Q`-register ops** (only on the cold mixed-lane blend path; note `cds_arm64` also stores per-batch pillar arrays on its stack frame via computed base pointers in `_bootstrap_4d`, while keeping the `_eval_pillar_4d` Taylor and all-big `_exp_4d` hot loops completely spill-free in `v0..v31`).
- **Measured Codegen Margin:** Once algorithmic advantages are equalized (moving `cds_c_simd` from 2-wide degree-8 to matched 4-wide degree 7/6/4 cut NEON-C latency from `31.02 ms` down to `22.07 ms`), raw hand-scheduled ARM64+NEON still retains a clean, reproducible **1.03×–1.04×** latency edge on Apple M5 Max with **3.0× smaller code size** and **zero dynamic library imports**.

---

## Reproducing Locally

```bash
# 1. Fetch the 13 gitignored ICE BofA OAS CSVs from FRED and verify all 22 SHA-256 pins
python3 scripts/fetch_data.py --download

# 2. (Optional) Read-only fail-closed manifest check
python3 scripts/fetch_data.py --verify

# 3. Run the full verification pipeline (builds all 3 binaries, Mach-O/reg31 audit, benchmarks, charts, pytest)
./scripts/verify.sh
```

---

## Scope, Limitations & Where We Lose

- **Single-Core Execution:** `dist/cds_arm64` is single-threaded to isolate per-core ARM64+NEON efficiency. Multi-core parallelism (`pthread`/Grand Central Dispatch) is not implemented or benchmarked here.
- **Mixed-Regime Batch Divergence:** When curves with widely different hazard rates (e.g., `AAA` vs `CCC`) share the same 4-curve vector batch, faster-converging lanes wait for the slowest lane's Newton iteration and hit the mixed Taylor/`_exp_4d` blend path — increasing latency from `21.35 ms` (tier-grouped) to `26.38 ms` (interleaved) for `cds_arm64` (and `22.07 ms` to `27.06 ms` for matched 4-wide `cds_c_simd`). Sorting curves by spread tier eliminates this penalty.
- **Full-Curve Upfront vs Market Quoted-Spread Convention:** Clean upfront here is computed by pricing the full piecewise-constant bootstrapped curve (matching exact multi-pillar par spreads `1Y..10Y`), whereas the ISDA standard single-name quoted-spread-to-upfront convention converts a single flat quoted spread using a flat hazard rate.
- **Simplified Schedule Conventions:** The engine models exact continuous-time piecewise-constant $r(t)$ and $\lambda(t)$ on arbitrary merged schedules (`K <= 64`, `M <= 8`), but omits full ISDA holiday calendars (`T+1` step-in, `T+3` cash settlement, Act/360 stub day-count rounding, and short/long first IMM stub conventions) implemented by the official ISDA C++ CDS Standard Model (`isda_cds_model`).
- **Unilateral Independent CVA Only:** The CVA calculation uses a deterministic exposure profile with zero wrong-way risk and no bilateral DVA/FVA adjustment.
- **OAS Proxy vs Quoted Single-Name CDS:** FRED ICE BofA OAS indices are cash-bond option-adjusted spreads, not direct CDS par-spread quotes (ignoring the CDS-bond basis and cheapest-to-deliver restructuring option).

---

## Author & License

**Md Deluair Hossen** (`deluair@users.noreply.github.com`) · MIT License (`LICENSE`).

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (cds-silicon):** **No for general production (`1.03×`, statistical tie vs matched NEON-C / LLVM) — Rust / C with explicit NEON intrinsics is the pragmatic choice.** Marginal +3%–4% win over matched 4-wide NEON-C (735k vs 711k curves/s) in a 16.4 KiB binary; matched Rust/C + NEON achieves ~97% of the throughput with full portability. Virtually all of the speedup over scalar C (`2.60×`) and high-level runtimes comes from algorithmic design and 128-bit NEON vectorization — both equally achievable in Rust (`std::arch::aarch64`) or C (`<arm_neon.h>`) with cross-platform portability and compile-time safety. Raw ARM64+NEON's distinct value here is the `16,752 B` zero-libc Mach-O footprint and direct instruction-level auditability.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched NEON-C / LLVM (`-O3 -mcpu=native`) | Scalar-C (`-O3` no-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`15,687 ISDA CDS Curves Hazard Bootstrap + CS01`) | **`21.35 ms`** (`1.00×`) | `22.07 ms` (**`1.03×`**) | `55.56 ms` (`2.60×`) | — (Scalar-C 2.60×) |
| **Binary Footprint & Imports** | **`16,752 B`**, `1,069` NEON/Q ops, **`0` libc/libm imports** | `50,696 B` (`clang`/LLVM; same backend as `rustc`) | ~`34–51 KiB` (`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.
