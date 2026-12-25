#!/usr/bin/env python3
"""Run internal analytic fixtures, expanded ULP audit, empirical FRED grid, and hardware benchmarks.

Writes machine-verified receipts strictly from actual binary runs to:
- results/benchmarks.json
- results/empirical_summary.json  (ONLY derived CDS model summary stats & latest-date cross-section;
                                   NO raw daily ICE BofA rating histories!)
- data/work/empirical_timeseries.json (gitignored local cache of derived 5Y hazards for Panel A plot)
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import mpmath as mp
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from python.cds_reference import (
    RATING_SERIES,
    TAYLOR_THRESH,
    build_empirical_fred_panel,
    eval_pillar_legs,
    make_internal_analytic_fixtures,
    pack_cds_input,
    pack_math_probe_input,
    price_curve_ref,
    unpack_cds_output,
)

DIST_DIR = REPO_ROOT / "dist"
WORK_DIR = REPO_ROOT / "data" / "work"
RES_DIR = REPO_ROOT / "results"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cpu_brand() -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except OSError:
        return platform.machine()


def analyze_disassembly(bin_path: Path) -> dict[str, int]:
    out = subprocess.check_output(["objdump", "-d", str(bin_path)], text=True)
    neon = 0
    total = 0
    q_stack_ops = 0
    for line in out.splitlines():
        if re.match(r"^\s*[0-9a-f]+:\s+[0-9a-f]{8}\s+", line):
            total += 1
            if re.search(r"\.(2d|16b|8b|4s|2s)\b|\b(ld1r|ldp\s+q|stp\s+q|ldr\s+q|str\s+q|fmaxp|fminp)\b", line):
                neon += 1
            if re.search(r"\b(ldr|str|ldp|stp)\s+q\d+.*\[sp", line):
                q_stack_ops += 1
    return {
        "neon_insn_count": neon,
        "total_insn_count": total,
        "whole_binary_q_sp_ops": q_stack_ops,
    }


def ulp_err(got: float, exact_mp: mp.mpf) -> float:
    ex = float(exact_mp)
    if got == ex:
        return 0.0
    if ex == 0.0:
        return abs(got) / 5e-324
    return abs(got - ex) / math.ulp(ex)


def run_math_probe() -> dict[str, object]:
    """Expanded 4,096-point direct math probe vs 70-digit mpmath (including edge & dense regimes)."""
    mp.mp.dps = 70
    rng = np.random.default_rng(42)
    exp_edge = np.array([
        -745.13, -740.0, -708.3964185322641, -500.0, -100.0, -50.25, -10.5, -2.5,
        -1.0, -0.6931471805599453, -0.34657359027997264, -0.29987, -0.05, -1e-4, -1e-7, -1e-12, 0.0,
        1e-12, 1e-7, 1e-4, 0.05, 0.34657359027997264, 0.6931471805599453, 1.0, 2.5,
        10.5, 50.25, 100.0, 300.0, 500.0, 700.0, 709.0, 709.7827,
    ], dtype=np.float64)
    exp_pts = np.concatenate([
        exp_edge,
        np.linspace(-1.0, 1.0, 2032),
        rng.uniform(-745.0, 709.7827, 2031),
    ])

    ln_edge = np.array([
        5e-324, 1e-323, 1e-320, 1e-315, 2.225073858507201e-308, 2.2250738585072014e-308,
        1e-300, 1e-200, 1e-100, 1e-50, 1e-10, 1e-4, 0.25, 0.5, 0.7071067811865475, 0.77988, 0.999,
        1.0, 1.001, 1.4142135623730951, 2.0, 2.718281828459045, 10.0, 100.0, 1e6,
        1e20, 1e50, 1e100, 1e200, 1e300, 1e307, 1e308, 1.7976931348623157e+308,
    ], dtype=np.float64)
    ln_pts = np.concatenate([
        ln_edge,
        np.linspace(0.5, 2.0, 2032),
        np.exp(rng.uniform(-744.0, 709.0, 2031)),
    ])
    assert exp_pts.size == ln_pts.size == 4096

    in_path = WORK_DIR / "bench_probe_in.bin"
    in_path.write_bytes(pack_math_probe_input(exp_pts, ln_pts))

    # Precompute 70-digit exact references once
    exp_exact = [mp.exp(mp.mpf(float(x))) for x in exp_pts]
    ln_exact = [mp.log(mp.mpf(float(x))) for x in ln_pts]

    results: dict[str, object] = {
        "n_points": int(exp_pts.size),
        "mpmath_dps": 70,
        "exp_range": [float(np.min(exp_pts)), float(np.max(exp_pts))],
        "ln_range": [float(np.min(ln_pts)), float(np.max(ln_pts))],
    }
    for exe in ("cds_c_simd", "cds_arm64"):
        out_path = WORK_DIR / f"bench_probe_{exe}.bin"
        subprocess.run([str(DIST_DIR / exe), str(in_path), str(out_path)], check=True)
        pr = unpack_cds_output(out_path.read_bytes())
        e_ulps = [ulp_err(float(pr["exp_out"][i]), exp_exact[i]) for i in range(exp_pts.size)]
        l_ulps = [ulp_err(float(pr["ln_out"][i]), ln_exact[i]) for i in range(ln_pts.size)]
        results[exe] = {
            "exp_max_ulp": max(e_ulps),
            "ln_max_ulp": max(l_ulps),
            "exp_m029987_ulp": e_ulps[11],
            "ln_077988_ulp": l_ulps[15],
            "subnormal_ln_5e_324": float(pr["ln_out"][0]),
            "subnormal_ln_exact": float(ln_exact[0]),
            "subnormal_exp_m745_13": float(pr["exp_out"][0]),
            "near_overflow_exp_709_7827": float(pr["exp_out"][32]),
        }
    return results


def run_internal_analytic_fixtures() -> list[dict[str, object]]:
    """Verify the 4 locally constructed internal analytic fixtures against true 70-digit mpmath."""
    mp.mp.dps = 70
    fix = make_internal_analytic_fixtures()
    sched = fix["schedule"]
    in_path = WORK_DIR / "bench_analytic_in.bin"
    in_path.write_bytes(
        pack_cds_input(sched, fix["r_fwd"], fix["spreads"], fix["recovery"], fix["coupon"], fix["notional"])
    )

    outs = {}
    for exe in ("cds_c", "cds_c_simd", "cds_arm64"):
        out_path = WORK_DIR / f"bench_analytic_{exe}.bin"
        subprocess.run([str(DIST_DIR / exe), str(in_path), str(out_path)], check=True)
        outs[exe] = unpack_cds_output(out_path.read_bytes())

    rows = []
    for i, name in enumerate(fix["names"]):
        ref = price_curve_ref(
            sched, fix["r_fwd"][:, i], fix["spreads"][:, i],
            float(fix["recovery"][i]), float(fix["coupon"][i]), float(fix["notional"][i]),
        )
        # True 70-digit mpmath repricing WITHOUT premature binary64 subtraction!
        lgd = mp.mpf(1) - mp.mpf(float(fix["recovery"][i]))
        p = mp.mpf(1)
        prot_acc = mp.mpf(0)
        rpv_acc = mp.mpf(0)
        mp_max_err = mp.mpf(0)
        for k in range(5):
            j0 = 0 if k == 0 else int(sched.pillar_end[k - 1])
            j1 = int(sched.pillar_end[k])
            lk = mp.mpf(float(outs["cds_arm64"]["hazard"][k, i]))
            for j in range(j0, j1):
                dt = mp.mpf(float(sched.dt[j]))
                acc = mp.mpf(float(sched.accrual_off[j]))
                pdt = mp.mpf(float(sched.pay_dt[j]))
                u = (mp.mpf(float(fix["r_fwd"][j, i])) + lk) * dt
                e = mp.exp(-u)
                phi1 = (1 - e) / u
                psi = (phi1 - e) / u
                p1 = p * e
                prot_acc += lk * dt * p * phi1
                rpv_acc += pdt * p1 + lk * dt * p * (acc * phi1 + dt * psi)
                p = p1
            s_mp = (lgd * prot_acc) / rpv_acc
            err_mp = abs(s_mp - mp.mpf(float(fix["spreads"][k, i])))
            mp_max_err = max(mp_max_err, err_mp)

        arm = outs["cds_arm64"]
        rows.append({
            "name": name,
            "spread_5y_bps": float(fix["spreads"][2, i] * 1e4),
            "coupon_bps": float(fix["coupon"][i] * 1e4),
            "recovery": float(fix["recovery"][i]),
            "hazard_5y_pct": float(arm["hazard"][2, i] * 100.0),
            "survival_5y_pct": float(arm["survival"][2, i] * 100.0),
            "rpv01_5y": float(arm["rpv01_target"][i]),
            "upfront_5y_pts": float(arm["upfront_target"][i] * 100.0),
            "cs01_parallel_usd": float(arm["cs01_parallel"][i]),
            "ir01_parallel_usd": float(arm["ir01_parallel"][i]),
            "rec01_usd": float(arm["rec01"][i]),
            "jtd_usd": float(arm["jtd"][i]),
            "cva_usd": float(arm["cva"][i]),
            "mpmath_70dps_par_resid": float(mp_max_err),
            "arm64_vs_ref_upfront_diff": abs(float(arm["upfront_target"][i]) - float(ref["upfront_target"])),
            "arm64_vs_c_hazard_max_diff": float(np.max(np.abs(arm["hazard"][:, i] - outs["cds_c"]["hazard"][:, i]))),
            "arm64_vs_simd_hazard_max_diff": float(np.max(np.abs(arm["hazard"][:, i] - outs["cds_c_simd"]["hazard"][:, i]))),
        })
    return rows


def measure_solver_diagnostics(panel: dict[str, object], arm64_out: dict[str, object]) -> dict[str, object]:
    """Measure exact Taylor vs exp regime shares and Newton iteration counts across the panel."""
    sched = panel["schedule"]
    r_fwd = panel["r_fwd"]
    spreads = panel["spreads"]
    rec = panel["recovery"]
    ratings = panel["meta_ratings"]
    haz = arm64_out["hazard"]

    # 1. Exact Taylor fraction (|u| < 0.05) across all 15,687 curves & CCC subset using converged hazards
    n_curves = rec.size
    total_intervals = 0
    taylor_intervals = 0
    ccc_total = 0
    ccc_taylor = 0
    for k in range(sched.pillar_end.size):
        j0 = 0 if k == 0 else int(sched.pillar_end[k - 1])
        j1 = int(sched.pillar_end[k])
        dt_slice = sched.dt[j0:j1, None]
        u = np.abs((r_fwd[j0:j1, :] + haz[k : k + 1, :]) * dt_slice)
        is_t = u < TAYLOR_THRESH
        total_intervals += is_t.size
        taylor_intervals += int(np.sum(is_t))
        ccc_mask = np.array([rt == "CCC" for rt in ratings])
        ccc_sub = is_t[:, ccc_mask]
        ccc_total += ccc_sub.size
        ccc_taylor += int(np.sum(ccc_sub))

    # 2. Exact Newton iteration count across 200 stratified curves (all 5 pillars)
    iters: list[int] = []
    step = max(1, n_curves // 200)
    for i in range(0, n_curves, step)[:200]:
        lgd = 1.0 - float(rec[i])
        p_prev, prot_prev, rpv_prev = 1.0, 0.0, 0.0
        for k in range(sched.pillar_end.size):
            j0 = 0 if k == 0 else int(sched.pillar_end[k - 1])
            j1 = int(sched.pillar_end[k])
            sk = float(spreads[k, i])
            lo, hi = 0.0, 10.0
            lam = min(max(sk / lgd, 1e-8), 5.0)
            used = 40
            for it in range(1, 41):
                pk, dpk, rk, drk, p_end = eval_pillar_legs(sched, r_fwd[:, i], j0, j1, p_prev, lam)
                f = lgd * (prot_prev + pk) - sk * (rpv_prev + rk)
                df = lgd * dpk - sk * drk
                if f < 0.0:
                    lo = lam
                else:
                    hi = lam
                if abs(f) < 1e-15 or (hi - lo) < 1e-15:
                    used = it
                    break
                if df > 1e-18:
                    cand = lam - f / df
                    lam = cand if lo < cand < hi else 0.5 * (lo + hi)
                else:
                    lam = 0.5 * (lo + hi)
            iters.append(used)
            pk, _, rk, _, p_end = eval_pillar_legs(sched, r_fwd[:, i], j0, j1, p_prev, lam)
            prot_prev += pk
            rpv_prev += rk
            p_prev = p_end

    # 3. Exact degree-7 phi1 max ULP on |u| < 0.05 vs 70-digit mpmath
    mp.mp.dps = 70
    u_grid = np.linspace(-0.04999, 0.04999, 1001)
    phi1_max_ulp = 0.0
    for uv in u_grid:
        if abs(uv) < 1e-12:
            continue
        u = float(uv)
        u2 = u * u
        u4 = u2 * u2
        top = (1.0 / 120.0 - u / 720.0) + u2 * (1.0 / 5040.0 - u / 40320.0)
        mid = 1.0 / 6.0 - u / 24.0
        low = 1.0 - 0.5 * u
        got = (low + u2 * mid) + u4 * top
        um = mp.mpf(u)
        ex = (1 - mp.exp(-um)) / um
        phi1_max_ulp = max(phi1_max_ulp, ulp_err(got, ex))

    return {
        "acc_zero_intervals": int(np.sum(sched.accrual_off == 0.0)),
        "total_schedule_intervals": int(sched.dt.size),
        "acc_zero_pct": float(100.0 * np.mean(sched.accrual_off == 0.0)),
        "taylor_interval_share_all_pct": 100.0 * taylor_intervals / total_intervals,
        "taylor_interval_share_ccc_pct": 100.0 * ccc_taylor / ccc_total,
        "newton_iters_min": min(iters),
        "newton_iters_mean": float(statistics.mean(iters)),
        "newton_iters_max": max(iters),
        "phi1_deg7_max_ulp_below_005": phi1_max_ulp,
    }


def bench_file(in_path: Path, n_runs: int = 9) -> dict[str, object]:
    exes = ("cds_c", "cds_c_simd", "cds_arm64")
    # Warm-up all three binaries
    for exe in exes:
        out_path = WORK_DIR / f"bench_out_{exe}.bin"
        subprocess.run([str(DIST_DIR / exe), str(in_path), str(out_path)], check=True)

    # Interleaved alternating-order trials to eliminate thermal/DVFS drift
    times_by_exe: dict[str, list[float]] = {e: [] for e in exes}
    ticks_by_exe: dict[str, list[int]] = {e: [] for e in exes}
    freq_by_exe: dict[str, int] = {e: 0 for e in exes}
    outputs: dict[str, dict[str, object]] = {}
    for run_idx in range(n_runs):
        order = exes if run_idx % 2 == 0 else tuple(reversed(exes))
        for exe in order:
            out_path = WORK_DIR / f"bench_out_{exe}.bin"
            subprocess.run([str(DIST_DIR / exe), str(in_path), str(out_path)], check=True)
            o = unpack_cds_output(out_path.read_bytes())
            times_by_exe[exe].append(float(o["elapsed_ms"]))
            ticks_by_exe[exe].append(int(o["elapsed_ticks"]))
            freq_by_exe[exe] = int(o["timer_freq"])
            outputs[exe] = o

    stats_by_exe: dict[str, object] = {}
    for exe in exes:
        o = outputs[exe]
        s_ms = sorted(times_by_exe[exe])
        med = statistics.median(s_ms)
        q1 = s_ms[len(s_ms) // 4]
        q3 = s_ms[(3 * len(s_ms)) // 4]
        n_curves = int(o["n_curves"])
        stats_by_exe[exe] = {
            "n_curves": n_curves,
            "n_runs": n_runs,
            "median_ms": med,
            "min_ms": s_ms[0],
            "max_ms": s_ms[-1],
            "iqr_ms": q3 - q1,
            "median_ticks": int(statistics.median(ticks_by_exe[exe])),
            "timer_freq_hz": freq_by_exe[exe],
            "curves_per_sec": n_curves / (med / 1000.0),
            "us_per_curve": (med * 1000.0) / n_curves,
            "max_par_resid": float(np.max(o["max_par_resid"])),
        }

    # Parity checks against cds_c
    parity = {}
    for exe in ("cds_c_simd", "cds_arm64"):
        diffs = {}
        for k in ("hazard", "survival", "rpv01_target", "prot_target", "upfront_target",
                  "cs01_parallel", "ir01_parallel", "rec01", "jtd", "bucket_cs01", "cva"):
            d = float(np.max(np.abs(outputs[exe][k] - outputs["cds_c"][k])))
            sc = max(1.0, float(np.max(np.abs(outputs["cds_c"][k]))))
            diffs[k] = {"max_abs": d, "max_rel": d / sc}
        parity[exe] = diffs

    m_c = stats_by_exe["cds_c"]["median_ms"]
    m_s = stats_by_exe["cds_c_simd"]["median_ms"]
    m_a = stats_by_exe["cds_arm64"]["median_ms"]
    return {
        "timings": stats_by_exe,
        "speedup_arm64_vs_c": m_c / m_a,
        "speedup_arm64_vs_c_simd": m_s / m_a,
        "speedup_c_simd_vs_c": m_c / m_s,
        "parity_vs_c": parity,
        "_arm64_out": outputs["cds_arm64"],
    }


def main() -> int:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Binary metadata, SHA-256 receipts & apples-to-apples disassembly metrics
    binaries = {}
    for name in ("cds_arm64", "cds_c", "cds_c_simd"):
        p = DIST_DIR / name
        dis_stats = analyze_disassembly(p)
        binaries[name] = {
            "path": f"dist/{name}",
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
            **dis_stats,
        }
    binaries["cds_c"]["compiler_flags"] = "clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize -lm (libm exp)"
    binaries["cds_c_simd"]["compiler_flags"] = "clang -O3 -mcpu=native (matched 4-wide NEON-C, degree 7/6/4 Estrin)"
    binaries["cds_arm64"]["compiler_flags"] = "Direct Python ARM64+NEON Mach-O emitter (zero libc/libm)"

    # 2. Expanded 4,096-point direct math probe vs 70-digit mpmath
    math_probe = run_math_probe()
    print(
        f"[probe N=4096] cds_arm64 exp_max_ulp={math_probe['cds_arm64']['exp_max_ulp']:.2f} "
        f"ln_max_ulp={math_probe['cds_arm64']['ln_max_ulp']:.2f}"
    )

    # 3. Internal analytic validation fixtures vs true 70-digit mpmath
    analytic_fixtures = run_internal_analytic_fixtures()
    for row in analytic_fixtures:
        print(
            f"[analytic] {row['name']:29s} | lam5Y={row['hazard_5y_pct']:6.3f}% | "
            f"Upf={row['upfront_5y_pts']:+8.4f}pts | mp70_err={row['mpmath_70dps_par_resid']:.2e}"
        )

    # 4. Build full real FRED panel with exact Treasury par-to-zero bootstrap
    panel = build_empirical_fred_panel(REPO_ROOT / "data" / "raw")
    n_total = int(panel["recovery"].size)
    sched = panel["schedule"]
    print(
        f"[treasury] latest 10Y par-bond price={panel['latest_10y_par_bond_price']:.6f} | "
        f"max par-bond error across all tenors/days={panel['max_par_bond_pricing_err']:.2e}"
    )

    # Entity-grouped ordering (recovery, rating, date)
    grp_order = sorted(
        range(n_total),
        key=lambda i: (panel["meta_recoveries"][i], panel["meta_ratings"][i], panel["meta_dates"][i]),
    )
    r_grp = panel["r_fwd"][:, grp_order]
    s_grp = panel["spreads"][:, grp_order]
    rec_grp = panel["recovery"][grp_order]
    cpn_grp = panel["coupon"][grp_order]
    notl_grp = panel["notional"][grp_order]
    dates_grp = [panel["meta_dates"][i] for i in grp_order]
    ratings_grp = [panel["meta_ratings"][i] for i in grp_order]
    recs_grp = [panel["meta_recoveries"][i] for i in grp_order]

    # Measure Python reference throughput on 200 stratified curves (evenly spanning all ratings & recoveries)
    py_idxs = np.linspace(0, n_total - 1, 200, dtype=int)
    t_py0 = time.perf_counter()
    for idx_py in py_idxs:
        price_curve_ref(
            sched, r_grp[:, idx_py], s_grp[:, idx_py],
            float(rec_grp[idx_py]), float(cpn_grp[idx_py]), float(notl_grp[idx_py]),
        )
    t_py1 = time.perf_counter()
    py_us_per_curve = ((t_py1 - t_py0) / 200.0) * 1e6
    py_est_full_ms = (py_us_per_curve * n_total) / 1000.0

    # Scaling sweep on real FRED curves (1k, 4k, 10k, full 15,687 grouped + full 15,687 interleaved)
    scaling = []
    full_arm64_out = None
    for n_sub in (1000, 4000, 10000, n_total):
        in_p = WORK_DIR / f"bench_fred_grp_{n_sub}.bin"
        in_p.write_bytes(
            pack_cds_input(sched, r_grp[:, :n_sub], s_grp[:, :n_sub], rec_grp[:n_sub], cpn_grp[:n_sub], notl_grp[:n_sub])
        )
        res = bench_file(in_p, n_runs=9)
        if n_sub == n_total:
            full_arm64_out = res["_arm64_out"]
        res_clean = {k: v for k, v in res.items() if k != "_arm64_out"}
        res_clean["n_curves"] = n_sub
        res_clean["layout"] = "grouped_by_tier"
        scaling.append(res_clean)
        t = res_clean["timings"]
        print(
            f"[bench grouped N={n_sub:5d}] cds_c={t['cds_c']['median_ms']:6.2f}ms | "
            f"cds_c_simd={t['cds_c_simd']['median_ms']:6.2f}ms | "
            f"cds_arm64={t['cds_arm64']['median_ms']:6.2f}ms | "
            f"vs_c={res_clean['speedup_arm64_vs_c']:.2f}x | vs_simd={res_clean['speedup_arm64_vs_c_simd']:.2f}x"
        )

    # Chronological interleaved layout (all 15,687 curves)
    in_int = WORK_DIR / "bench_fred_interleaved.bin"
    in_int.write_bytes(
        pack_cds_input(sched, panel["r_fwd"], panel["spreads"], panel["recovery"], panel["coupon"], panel["notional"])
    )
    res_int = bench_file(in_int, n_runs=9)
    res_int_clean = {k: v for k, v in res_int.items() if k != "_arm64_out"}
    res_int_clean["n_curves"] = n_total
    res_int_clean["layout"] = "chronological_interleaved"
    t_int = res_int_clean["timings"]
    print(
        f"[bench interlv N={n_total:5d}] cds_c={t_int['cds_c']['median_ms']:6.2f}ms | "
        f"cds_c_simd={t_int['cds_c_simd']['median_ms']:6.2f}ms | "
        f"cds_arm64={t_int['cds_arm64']['median_ms']:6.2f}ms | "
        f"vs_c={res_int_clean['speedup_arm64_vs_c']:.2f}x | vs_simd={res_int_clean['speedup_arm64_vs_c_simd']:.2f}x"
    )

    assert full_arm64_out is not None
    full_grp_res = scaling[-1]
    arm64_grp_us = full_grp_res["timings"]["cds_arm64"]["us_per_curve"]
    arm64_int_us = res_int_clean["timings"]["cds_arm64"]["us_per_curve"]

    # Map grouped output back to panel order for diagnostics
    inv_order = np.empty(n_total, dtype=int)
    for pos, orig_i in enumerate(grp_order):
        inv_order[orig_i] = pos
    panel_haz = full_arm64_out["hazard"][:, inv_order]
    solver_diag = measure_solver_diagnostics(panel, {"hazard": panel_haz})

    bench_receipt = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),  # noqa: UP017
        "machine": {
            "cpu": cpu_brand(),
            "arch": platform.machine(),
            "os": platform.platform(),
        },
        "binaries": binaries,
        "treasury_bootstrap": {
            "n_treasury_series": 9,
            "latest_10y_par_bond_price": panel["latest_10y_par_bond_price"],
            "max_par_bond_pricing_err": panel["max_par_bond_pricing_err"],
        },
        "math_probe": math_probe,
        "internal_analytic_fixtures": analytic_fixtures,
        "solver_diagnostics": solver_diag,
        "python_reference": {
            "sample_curves": 200,
            "sampling_method": "stratified_uniform_across_all_ratings_and_recoveries",
            "us_per_curve": py_us_per_curve,
            "extrapolated_full_15687_ms": py_est_full_ms,
            "extrapolated_speedup_grouped": py_us_per_curve / arm64_grp_us,
            "extrapolated_speedup_interleaved": py_us_per_curve / arm64_int_us,
        },
        "scaling_grouped": scaling,
        "full_grouped": full_grp_res,
        "full_interleaved": res_int_clean,
    }
    (RES_DIR / "benchmarks.json").write_text(json.dumps(bench_receipt, indent=2) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # 5. Extract Derived CDS Model Cross-Section & Summary Stats ONLY
    #    (NO raw daily ICE BofA rating histories committed to results/!)
    # ------------------------------------------------------------------
    latest_date = panel["common_dates"][-1]
    first_date = panel["common_dates"][0]
    rating_order = [r[0] for r in RATING_SERIES]

    latest_40 = []
    recovery_grid = []
    for r_label in rating_order:
        for rec_target in (0.20, 0.40, 0.60):
            matches = [
                idx for idx in range(n_total)
                if dates_grp[idx] == latest_date
                and ratings_grp[idx] == r_label
                and abs(recs_grp[idx] - rec_target) < 1e-9
            ]
            assert len(matches) == 1
            idx = matches[0]
            rec_row = {
                "date": latest_date,
                "rating": r_label,
                "recovery": rec_target,
                "coupon_bps": float(cpn_grp[idx] * 1e4),
                "hazards_pct": [float(full_arm64_out["hazard"][k, idx] * 100.0) for k in range(5)],
                "survivals_pct": [float(full_arm64_out["survival"][k, idx] * 100.0) for k in range(5)],
                "rpv01_5y": float(full_arm64_out["rpv01_target"][idx]),
                "prot_5y_pct": float(full_arm64_out["prot_target"][idx] * 100.0),
                "upfront_5y_pts": float(full_arm64_out["upfront_target"][idx] * 100.0),
                "upfront_10y_pts": float(full_arm64_out["upfront_10y"][idx] * 100.0),
                "cs01_parallel_usd": float(full_arm64_out["cs01_parallel"][idx]),
                "bucket_cs01_usd": [float(full_arm64_out["bucket_cs01"][k, idx]) for k in range(5)],
                "ir01_parallel_usd": float(full_arm64_out["ir01_parallel"][idx]),
                "rec01_usd": float(full_arm64_out["rec01"][idx]),
                "jtd_usd": float(full_arm64_out["jtd"][idx]),
                "cva_usd": float(full_arm64_out["cva"][idx]),
                "max_par_resid": float(full_arm64_out["max_par_resid"][idx]),
            }
            recovery_grid.append(rec_row)
            if abs(rec_target - 0.40) < 1e-9:
                latest_40.append(rec_row)

    # Derived model summary stats over the 747-day panel (git-tracked),
    # while daily derived hazard series go ONLY to gitignored data/work/ for local Panel A plotting
    local_ts_derived: dict[str, dict[str, list[object]]] = {}
    summary_stats_by_rating = []
    for r_label in rating_order:
        idxs = [
            idx for idx in range(n_total)
            if ratings_grp[idx] == r_label and abs(recs_grp[idx] - 0.40) < 1e-9
        ]
        d_list = [dates_grp[i] for i in idxs]
        lam5 = [float(full_arm64_out["hazard"][2, i] * 100.0) for i in idxs]
        s5 = [float(full_arm64_out["survival"][2, i] * 100.0) for i in idxs]
        upf5 = [float(full_arm64_out["upfront_target"][i] * 100.0) for i in idxs]
        cs01 = [float(full_arm64_out["cs01_parallel"][i]) for i in idxs]
        cva = [float(full_arm64_out["cva"][i]) for i in idxs]
        local_ts_derived[r_label] = {
            "dates": d_list,
            "hazard_5y_pct": lam5,
        }
        i_max = int(np.argmax(lam5))
        i_min = int(np.argmin(lam5))
        summary_stats_by_rating.append({
            "rating": r_label,
            "n_days": len(idxs),
            "mean_hazard_5y_pct": float(np.mean(lam5)),
            "min_hazard_5y_pct": lam5[i_min],
            "min_hazard_date": d_list[i_min],
            "max_hazard_5y_pct": lam5[i_max],
            "max_hazard_date": d_list[i_max],
            "mean_survival_5y_pct": float(np.mean(s5)),
            "mean_upfront_5y_pts": float(np.mean(upf5)),
            "mean_cs01_usd": float(np.mean(cs01)),
            "mean_cva_usd": float(np.mean(cva)),
        })

    # Write local-only derived timeseries for Panel A chart rendering (gitignored under data/work/)
    (WORK_DIR / "empirical_timeseries.json").write_text(
        json.dumps(local_ts_derived, indent=2) + "\n",
        encoding="utf-8",
    )

    port_cva = sum(r["cva_usd"] for r in latest_40)
    port_cs01 = sum(r["cs01_parallel_usd"] for r in latest_40)
    port_ir01 = sum(r["ir01_parallel_usd"] for r in latest_40)
    port_jtd = sum(r["jtd_usd"] for r in latest_40)

    empirical = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),  # noqa: UP017
        "redistribution_note": (
            "Contains ONLY derived CDS model summary statistics and latest-date cross-section model outputs. "
            "Raw ICE BofA OAS CSVs and daily ICE spread histories are excluded from git; run "
            "`python3 scripts/fetch_data.py --download` to fetch them locally from FRED."
        ),
        "date_range": [first_date, latest_date],
        "n_trading_days": len(panel["common_dates"]),
        "n_rating_tiers": len(rating_order),
        "recovery_scenarios": [0.20, 0.40, 0.60],
        "n_total_curves": n_total,
        "notional_per_curve_usd": 10_000_000.0,
        "latest_10y_par_bond_price": panel["latest_10y_par_bond_price"],
        "max_par_bond_pricing_err": panel["max_par_bond_pricing_err"],
        "max_par_resid_all_15687": float(np.max(full_arm64_out["max_par_resid"])),
        "latest_40_recovery": latest_40,
        "latest_recovery_grid": recovery_grid,
        "portfolio_7name_latest_40": {
            "date": latest_date,
            "total_notional_usd": 70_000_000.0,
            "total_cs01_usd": port_cs01,
            "total_ir01_usd": port_ir01,
            "total_jtd_usd": port_jtd,
            "total_cva_usd": port_cva,
        },
        "panel_stats_40_recovery": summary_stats_by_rating,
    }
    (RES_DIR / "empirical_summary.json").write_text(json.dumps(empirical, indent=2) + "\n", encoding="utf-8")
    print(f"[receipts] wrote results/benchmarks.json and results/empirical_summary.json (N={n_total})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
