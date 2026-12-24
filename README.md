![cds-silicon header](assets/header.jpg)

# cds-silicon

**ISDA Standard Model Credit Default Swap (CDS) Hazard-Curve Bootstrap, Exact Piecewise-Constant Protection & Accrual-on-Default Pricing, Upfront/Running Spread Conversion, Full Risk Ladder (CS01, Bucketed CS01, IR01, Recovery01, JTD), and Unilateral Portfolio CVA — Raw Apple Silicon ARM64 + NEON Machine Code.**

`dist/cds_arm64` is a **16,752-byte standalone ad-hoc codesigned ARM64 Mach-O executable** emitted directly from Python (`emitter/build_cds_arm64.py`) with **zero `libc`/`libm` imports** (`otool -L` empty, `nm -u` empty `rc=0`) and **809 NEON vector instructions**. On Apple M5 Max, it evaluates **15,687 real daily/rating/recovery credit curves** derived from Federal Reserve H.15 Treasury yields and ICE BofA US Corporate/High-Yield OAS indices in **21.44 ms** (**731,697 curves/s**, **1.37 µs/curve**) — **1.45× faster than fair `-O3 -mcpu=native` NEON-C (`cds_c_simd`)**, **2.59× faster than fair scalar C (`cds_c`)**, and **393.6× faster than the pure-Python reference**, while reproducing every quoted par spread to **≤ 1.07 × 10⁻¹⁵** residual.

![cds-silicon empirical grid and benchmarks](assets/cds_benchmark.png)

---

## Key Verified Receipts (`Apple M5 Max`, `2026-12-24`)

| Metric | Value | Source Receipt |
|---|---|---|
| Standalone Binary (`dist/cds_arm64`) | **16,752 bytes** (`2,420` insns, `809` NEON ops, `0` dylibs, `0` undefs, `0` `x18`/`udf`) | `results/benchmarks.json` |
| Direct Math Probe (`_exp_4d`, `[-745.13, +709.7827]`) | **≤ 1.0 ULP** vs 50-digit `mpmath` (`exp(-745.13) = 5e-324`, `exp(709.7827) = 1.79767e+308`) | `results/benchmarks.json` |
| Direct Math Probe (`_ln_2d`, `[5e-324, 1.79769e+308]`) | **≤ 2.0 ULP** vs 50-digit `mpmath` (`ln(5e-324) = -744.4400719213812`, exact) | `results/benchmarks.json` |
| ISDA Standard Validation Fixtures (4 canonical curves) | **≤ 1.94 × 10⁻¹⁶** par-spread residual vs 50-digit `mpmath` | `results/benchmarks.json` |
| Empirical Panel Size (Real FRED CSVs, Zero Mock Data) | **15,687 curves** (`747` trading days `2023-12-26..2026-12-22` × `7` ratings × `3` recoveries) | `results/empirical_summary.json` |
| Max Par-Spread Residual (All 15,687 Real Curves) | **1.07 × 10⁻¹⁵** (100× tighter than `1e-13` gate) | `results/benchmarks.json` |
| Full Panel Latency (`N = 15,687`, Entity-Grouped) | **21.44 ms** (`cds_arm64`) vs **31.02 ms** (`cds_c_simd`) vs **55.51 ms** (`cds_c`) | `results/benchmarks.json` |
| Speedup (`N = 15,687`, Entity-Grouped) | **1.45× vs NEON-C** · **2.59× vs Scalar C** · **393.6× vs Python Ref** | `results/benchmarks.json` |
| Speedup (`N = 15,687`, Chronological Interleaved) | **1.23× vs NEON-C** (`26.55 ms` vs `32.63 ms`) · **2.09× vs Scalar C** (`55.58 ms`) | `results/benchmarks.json` |

---

## Exact ISDA Standard Model Mathematics

On the merged 41-interval grid $[t_{j-1}, t_j]$ combining Federal Reserve H.15 Treasury knots (`1M, 3M, 6M, 1Y, 2Y, 3Y, 5Y, 7Y, 10Y`), quarterly IMM coupon payment dates (`0.25Y`), and ISDA standard CDS pillars (`1Y, 3Y, 5Y, 7Y, 10Y`), the instantaneous forward discount rate $r(t) = r_j$ and forward default intensity $\lambda(t) = \lambda_{k(j)}$ are piecewise constant on every sub-interval of length $\Delta = t_j - t_{j-1}$ with accrued offset $a_j = t_{j-1} - T_{m-1}$.

Let $P_0 = D(t_{j-1})S(t_{j-1})$, $u = (r_j + \lambda_j)\Delta$, $E = e^{-u}$, $P_1 = P_0 E$, and define the three dimensionless analytic integration kernels:

$$\phi_1(u) = \frac{1 - e^{-u}}{u}, \qquad \psi(u) = \frac{\phi_1(u) - e^{-u}}{u}, \qquad \chi(u) = \frac{2\psi(u) - e^{-u}}{u}$$

For $|u| < 0.05$, the kernels are evaluated via Estrin Taylor polynomials (`< 0.5 ULP` for $\phi_1$ and $E = 1 - u\phi_1$, eliminating catastrophic cancellation as $r + \lambda \to 0$); for $|u| \ge 0.05$, they use exact closed-form division backed by split-$k$ Cody-Waite `_exp_4d`.

1. **Protection Leg (exact continuous-time integral):**
   $$\text{ProtPV}(T_k) = (1 - R) \sum_{j: t_j \le T_k} \lambda_j \Delta_j P_{j-1} \phi_1(u_j)$$
2. **Risky PV01 (Fee Leg + Exact Analytic Accrual-on-Default):**
   $$\text{RPV01}(T_k) = \sum_{j: t_j \le T_k} \Big[\text{pay\_dt}_j P_j + \lambda_j \Delta_j P_{j-1}\big(a_j \phi_1(u_j) + \Delta_j \psi(u_j)\big)\Big]$$
3. **Exact Analytic Newton-Raphson Bootstrap & No-Arbitrage Rejection:**
   Within pillar $k$, $\partial P/\partial \lambda_k = -\tau P$ where $\tau = t - T_{k-1}$, yielding exact analytic derivatives $\partial \text{Prot}/\partial\lambda_k$ and $\partial \text{RPV01}/\partial\lambda_k$ using $(\phi_1, \psi, \chi)$ in the same single interval pass. Safeguarded Newton-Raphson converges in 3–5 iterations to $|f_k| < 10^{-15}$. Curves requiring negative forward intensity ($f_k(0) > 10^{-15}$) are rejected deterministically with `EXIT_NEG_HAZARD = 14`.
4. **Upfront, Risk Ladder, JTD & Unilateral CVA (unit notional scaled by $N$):**
   - **Clean Upfront:** $\text{Upfront} = \text{ProtPV}(T^*) - c_{\text{std}} \cdot \text{RPV01}(T^*)$ (`100 bp` IG / `500 bp` HY)
   - **Parallel CS01:** $+1\text{ bp}$ parallel shift to all quoted par spreads with full curve re-bootstrap
   - **Bucketed CS01:** $+1\text{ bp}$ shift to each pillar $m$ individually, reusing exact prefix $[0..m-1]$
   - **Sticky-Spread IR01 & Recovery01:** $+1\text{ bp}$ parallel shift to discount forwards $r_j$ and $+1\%$ shift to $R$ with full re-bootstrap keeping quoted par spreads fixed
   - **Protection-Buyer JTD:** $N \cdot ((1 - R) - \text{Upfront})$
   - **Unilateral Portfolio CVA:** $N (1 - R) \sum_{j=0}^{K-1} E_{\text{mid},j} \cdot I_{\text{prot},j}$ on a 10Y humped positive exposure profile ($E_{\text{mid},j} = 0.10 \sin(\pi t_{\text{mid},j}/10)$)

---

## Primary Public Data & Honest Proxy Disclosure

All 25 primary CSV files in `data/raw/` are downloaded directly from **Federal Reserve Economic Data (FRED)** and pinned by SHA-256 in `data/manifest.json`:

- **Discount Curve (12 series, Federal Reserve Board H.15 & NY Fed):** `DGS1MO`, `DGS3MO`, `DGS6MO`, `DGS1`, `DGS2`, `DGS3`, `DGS5`, `DGS7`, `DGS10`, `DGS20`, `DGS30`, `SOFR`. Semi-annual H.15 CMT yields are converted via $z(T) = 2\ln(1 + y(T)/2)$ and stripped into piecewise-constant forward rates $r_j$ reproducing every Treasury knot discount factor exactly.
- **Credit Term Structures (13 series, ICE Data Indices LLC via FRED):** Rating-tier OAS (`BAMLC0A1CAAA`, `BAMLC0A2CAA`, `BAMLC0A3CA`, `BAMLC0A4CBBB`, `BAMLH0A1HYBB`, `BAMLH0A2HYB`, `BAMLH0A3HYC`) and US Corporate maturity-bucket OAS (`BAMLC1A0C13Y`, `BAMLC2A0C35Y`, `BAMLC3A0C57Y`, `BAMLC4A0C710Y`, `BAMLC7A0C1015Y`, `BAMLC8A0C15PY`).

> **Explicit OAS-to-CDS Proxy Disclosure:** Direct single-name Markit/ICE CDS par-spread feeds are proprietary. Here, public FRED ICE BofA US Corporate & High-Yield OAS indices are mapped transparently into 1Y/3Y/5Y/7Y/10Y ISDA CDS par-spread curves: the corporate maturity-bucket curve supplies the daily term-structure shape normalized at 5Y (proportional scaling when headline OAS ≤ 5Y corporate OAS so tight IG spreads stay positive; additive basis-point slope differential when headline OAS > 5Y corporate OAS so wide HY/CCC spreads remain arbitrage-free instead of exploding multiplicatively at 10Y). Public FRED downloads of ICE BofA OAS series carry a rolling 3-year window (`2023-12-26` to `2026-12-22`, 747 common trading days across all 22 core series), yielding `747 × 7 ratings × 3 recovery rates (20%/40%/60%) = 15,687` empirical curves. Four deterministic **ISDA Standard Model validation fixtures** (flat IG, sloping IG, distressed HY, zero-rate Taylor limit) are verified independently against 50-digit `mpmath`.

---

## Empirical Credit-Curve & Risk Results (`FRED 2026-12-22`, `$10M` Notional, `R = 40%`)

| Tier | Std Cpn | 5Y Spread | λ₅Y (%/yr) | S(5Y) | RPV01₅Y | 5Y Upfront | Parallel CS01 | IR01 | Sticky Rec01 | Buyer JTD | Unilateral CVA | 10Y Upfront |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **AAA** | 100 bp | 48.0 bp | 1.016% | 96.04% | 4.3458 | −2.260 pts | $4,433.4 | +$56.7 | +$65.0 | $6.226M | $29,786 | −3.114 pts |
| **AA** | 100 bp | 68.0 bp | 1.442% | 94.43% | 4.3152 | −1.381 pts | $4,367.9 | +$34.5 | +$56.2 | $6.138M | $41,547 | −1.238 pts |
| **A** | 100 bp | 80.0 bp | 1.698% | 93.48% | 4.2969 | −0.859 pts | $4,329.1 | +$21.5 | +$41.1 | $6.086M | $48,427 | −0.142 pts |
| **BBB** | 100 bp | 122.0 bp | 2.464% | 90.25% | 4.2290 | +0.930 pts | $4,191.0 | −$23.1 | −$69.3 | $5.907M | $67,747 | +3.079 pts |
| **BB** | 500 bp | 211.0 bp | 3.956% | 83.80% | 4.0852 | −11.806 pts | $4,539.6 | +$288.9 | +$1,555.1 | $7.181M | $101,066 | −17.932 pts |
| **B** | 500 bp | 399.0 bp | 7.108% | 71.66% | 3.8028 | −3.841 pts | $3,945.6 | +$91.2 | +$951.0 | $6.384M | $157,102 | −4.694 pts |
| **CCC** | 500 bp | 1,341.0 bp | 22.964% | 32.66% | 2.7355 | +23.005 pts | $1,988.7 | −$466.5 | −$16,755.1 | $3.699M | $265,744 | +29.392 pts |

- **Equal-Weight 7-Tier Portfolio (`$70M` total notional on `2026-12-22`):** Parallel CS01 = **$27,795/bp**, Net IR01 = **+$3.22/bp** (positive and negative upfront coupons nearly offset), Aggregate Buyer JTD = **$41.62M**, Unilateral CVA = **$711,418**.
- **2023–2026 Cycle Extremes (`R = 40%`):** IG & BB/B hazard rates spiked synchronously during the April 2025 tariff selloff (`BBB` peaked at **3.03%** on `2025-04-09`, `BB` at **5.68%** on `2025-04-08`, `B` at **8.70%** on `2025-04-07`), while distressed `CCC` decompressed sharply in late 2026, peaking at **24.43%** on `2026-11-25` (5Y survival compressed to **32.66%** on `2026-12-22`, falling from **43.3%** at `R=20%` to **18.5%** at `R=60%`).

---

## Hardware Benchmarks (`Apple M5 Max`, `CNTVCT_EL0` Median of 9 Runs)

All three binaries consume the exact same SoA `CDSI0001` binary file, execute identical pre-touch, timer boundaries (`ISBs + CNTVCT_EL0`), Newton-Raphson tolerances, and full risk/CVA ladders:

| Curves (`N`) | Layout | `cds_c` (Scalar `-O3`) | `cds_c_simd` (NEON `-O3`) | `cds_arm64` (Raw ARM64+NEON) | Throughput (`cds_arm64`) | vs Scalar C | vs NEON-C | Max Residual |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `1,000` | Entity-grouped | 3.51 ms | 1.89 ms | **1.31 ms** | 765,746 /s | **2.68×** | **1.44×** | 5.20e-18 |
| `4,000` | Entity-grouped | 13.96 ms | 7.54 ms | **5.22 ms** | 766,645 /s | **2.68×** | **1.44×** | 7.49e-16 |
| `10,000` | Entity-grouped | 35.04 ms | 19.10 ms | **13.20 ms** | 757,674 /s | **2.66×** | **1.45×** | 1.05e-15 |
| `15,687` | Entity-grouped | 55.51 ms | 31.02 ms | **21.44 ms** | 731,697 /s | **2.59×** | **1.45×** | 1.07e-15 |
| `15,687` | Chronological interleaved | 55.58 ms | 32.63 ms | **26.55 ms** | 590,906 /s | **2.09×** | **1.23×** | 1.07e-15 |

### Why `cds_arm64` Beats Fair `-O3 -mcpu=native` NEON-C (`cds_c_simd`)
1. **4-Curve Dual-Bank NEON ILP (`2 × .2d`):** Processes 4 float64 curves simultaneously across two interleaved register banks (`Bank A` + `Bank B`), saturating Apple Silicon's 4-wide NEON FP execution pipelines while `LDP Q, Q, [ptr], #32` streams 4 curves per load instruction.
2. **Zero-Spill Hot Integration Loop:** Clang `-O3` emitted **195 `Q`-register stack spills/reloads** inside `dist/cds_c_simd` due to 15+ live `float64x2_t` accumulators and polynomial constants. `dist/cds_arm64` holds all 14 persistent state vectors and 18 scratch vectors in `v0..v31` with **zero stack spills** on both the fast Taylor path and the all-big `_exp_4d` closed-form path.
3. **Dual-Bank `_exp_4d` + All-Big Skip-Taylor Branch:** When `min(|u|) >= 0.05` (100% of upper-bracket checks and distressed CCC intervals), `cds_arm64` bypasses dead Taylor evaluation and executes a zero-spill 4-wide Cody-Waite + degree-13 Estrin + split-$k$ `_exp_4d` with paired `LDP Q` constant loads.
4. **Algebraic Zero-Copy Accumulation:** Reuses `w1 = dt_p - ld_p * tau` in-place, shares `t_psi = w2 * psi` between `dprot` and `AoD`, and takes a zero-cost scalar `cbnz` fast branch on `acc[j] == 0` (95.1% of standard IMM intervals) without losing generality for arbitrary schedules.

---

## Reproducing Locally

```bash
# 1. Verify pinned FRED CSV manifest (read-only, fail-closed)
python3 scripts/fetch_data.py --verify

# 2. Run the full verification pipeline (builds all 3 binaries, Mach-O audit, benchmarks, charts, pytest)
./scripts/verify.sh
```

---

## Scope, Limitations & Where We Lose

- **Single-Core Execution:** `dist/cds_arm64` is deliberately single-threaded to isolate raw ARM64+NEON instruction-level efficiency. For multi-million-entity intraday CVA grids, dispatching chunks across Apple Silicon's P-cores via `pthread`/Grand Central Dispatch (or AMX/GPU for dense correlation copulas) would multiply throughput linearly.
- **Mixed-Regime Batch Divergence:** When curves with wildly different default intensities (e.g., `AAA` at `48 bp` and `CCC` at `1,341 bp`) are interleaved into the same 4-curve vector batch, the faster-converging lanes wait for the slowest lane's Newton iteration and hit the mixed Taylor/`_exp_4d` blend path — reducing the speedup over 2-wide `cds_c_simd` from **1.45×** (tier-grouped) to **1.23×** (interleaved). Sorting or bucketing curves by spread tier eliminates this penalty.
- **Simplified Schedule Conventions:** The engine models exact continuous-time piecewise-constant $r(t)$ and $\lambda(t)$ on arbitrary merged schedules (`K <= 64`, `M <= 8`), but omits full ISDA holiday calendars (`T+1` step-in, `T+3` cash settlement, Act/360 stub day-count rounding, and short/long first IMM stub conventions) that production front-office libraries such as the official ISDA C++ CDS Standard Model (`isda_cds_model`) implement.
- **Unilateral Independent CVA Only:** The included CVA calculation uses a deterministic exposure profile with zero wrong-way risk (zero correlation between credit intensity and underlying exposure) and no bilateral DVA/FVA funding adjustment.
- **OAS Proxy vs Quoted Single-Name CDS:** Public FRED ICE BofA OAS indices are cash-bond option-adjusted spreads, not direct CDS par-spread quotes (ignoring the CDS-bond basis and cheapest-to-deliver restructuring option).

---

## Author & License

**Md Deluair Hossen** (`deluair@users.noreply.github.com`) · MIT License (`LICENSE`).
