#!/usr/bin/env python3
"""Run ISDA validation, math ULP audit, empirical FRED grid, and hardware benchmarks.

Writes machine-verified receipts strictly from actual binary runs to:
- results/benchmarks.json
- results/empirical_summary.json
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

from python.cds_reference import (  # noqa: E402
    RATING_SERIES,
    build_empirical_fred_panel,
    make_isda_validation_fixtures,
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
    except Exception:
        return platform.machine()


def count_neon_insns(bin_path: Path) -> tuple[int, int]:
    out = subprocess.check_output(["objdump", "-d", str(bin_path)], text=True)
    neon = 0
    total = 0
    for line in out.splitlines():
        if re.match(r"^\s*[0-9a-f]+:\s+[0-9a-f]{8}\s+", line):
            total += 1
            if re.search(r"\.(2d|16b|8b|4s|2s)\b|\b(ld1r|ldp\s+q|stp\s+q|ldr\s+q|str\s+q|fmaxp|fminp)\b", line):
                neon += 1
    return neon, total


def ulp_err(got: float, exact_mp: mp.mpf) -> float:
    ex = float(exact_mp)
    if got == ex:
        return 0.0
    if ex == 0.0:
        return abs(got) / 5e-324
    return abs(got - ex) / math.ulp(ex)


def run_math_probe() -> dict[str, object]:
    mp.mp.dps = 50
    exp_pts = [
        -745.13, -740.0, -708.3964185322641, -500.0, -100.0, -50.25, -10.5, -2.5,
        -1.0, -0.6931471805599453, -0.34657359027997264, -0.05, -1e-4, -1e-7, -1e-12, 0.0,
        1e-12, 1e-7, 1e-4, 0.05, 0.34657359027997264, 0.6931471805599453, 1.0, 2.5,
        10.5, 50.25, 100.0, 300.0, 500.0, 700.0, 709.0, 709.7827,
    ]
    ln_pts = [
        5e-324, 1e-323, 1e-320, 1e-315, 2.225073858507201e-308, 2.2250738585072014e-308,
        1e-300, 1e-200, 1e-100, 1e-50, 1e-10, 1e-4, 0.25, 0.5, 0.7071067811865475, 0.999,
        1.0, 1.001, 1.4142135623730951, 2.0, 2.718281828459045, 10.0, 100.0, 1e6,
        1e20, 1e50, 1e100, 1e200, 1e300, 1e307, 1e308, 1.7976931348623157e+308,
    ]
    assert len(exp_pts) == len(ln_pts) == 32
    in_path = WORK_DIR / "bench_probe_in.bin"
    in_path.write_bytes(pack_math_probe_input(exp_pts, ln_pts))

    results: dict[str, object] = {"n_points": len(exp_pts), "exp_range": [min(exp_pts), max(exp_pts)], "ln_range": [min(ln_pts), max(ln_pts)]}
    for exe in ("cds_c_simd", "cds_arm64"):
        out_path = WORK_DIR / f"bench_probe_{exe}.bin"
        subprocess.run([str(DIST_DIR / exe), str(in_path), str(out_path)], check=True)
        pr = unpack_cds_output(out_path.read_bytes())
        e_ulps = [ulp_err(float(pr["exp_out"][i]), mp.exp(mp.mpf(exp_pts[i]))) for i in range(len(exp_pts))]
        l_ulps = [ulp_err(float(pr["ln_out"][i]), mp.log(mp.mpf(ln_pts[i]))) for i in range(len(ln_pts))]
        results[exe] = {
            "exp_max_ulp": max(e_ulps),
            "ln_max_ulp": max(l_ulps),
            "subnormal_ln_5e_324": float(pr["ln_out"][0]),
            "subnormal_ln_exact": float(mp.log(mp.mpf(5e-324))),
            "subnormal_exp_m745_13": float(pr["exp_out"][0]),
            "near_overflow_exp_709_7827": float(pr["exp_out"][-1]),
        }
    return results


def run_isda_fixtures() -> list[dict[str, object]]:
    mp.mp.dps = 50
    fix = make_isda_validation_fixtures()
    sched = fix["schedule"]
    in_path = WORK_DIR / "bench_isda_in.bin"
    in_path.write_bytes(
        pack_cds_input(sched, fix["r_fwd"], fix["spreads"], fix["recovery"], fix["coupon"], fix["notional"])
    )

    outs = {}
    for exe in ("cds_c", "cds_c_simd", "cds_arm64"):
        out_path = WORK_DIR / f"bench_isda_{exe}.bin"
        subprocess.run([str(DIST_DIR / exe), str(in_path), str(out_path)], check=True)
        outs[exe] = unpack_cds_output(out_path.read_bytes())

    rows = []
    for i, name in enumerate(fix["names"]):
        ref = price_curve_ref(
            sched, fix["r_fwd"][:, i], fix["spreads"][:, i],
            float(fix["recovery"][i]), float(fix["coupon"][i]), float(fix["notional"][i]),
        )
        # Verify 50-digit mpmath residual of cds_arm64 bootstrapped hazards
        lgd = mp.mpf(1) - mp.mpf(float(fix["recovery"][i]))
        p = mp.mpf(1)
        prot_acc = mp.mpf(0)
        rpv_acc = mp.mpf(0)
        mp_max_err = 0.0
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
            mp_max_err = max(mp_max_err, abs(float(s_mp) - float(fix["spreads"][k, i])))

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
            "mpmath_50dps_par_resid": mp_max_err,
            "arm64_vs_ref_upfront_diff": abs(float(arm["upfront_target"][i]) - float(ref["upfront_target"])),
            "arm64_vs_c_hazard_max_diff": float(np.max(np.abs(arm["hazard"][:, i] - outs["cds_c"]["hazard"][:, i]))),
        })
    return rows


def bench_file(in_path: Path, n_runs: int = 9) -> dict[str, object]:
    stats_by_exe: dict[str, object] = {}
    outputs = {}
    for exe in ("cds_c", "cds_c_simd", "cds_arm64"):
        out_path = WORK_DIR / f"bench_out_{exe}.bin"
        # Warm-up run
        subprocess.run([str(DIST_DIR / exe), str(in_path), str(out_path)], check=True)
        times_ms = []
        ticks_list = []
        freq = 0
        for _ in range(n_runs):
            subprocess.run([str(DIST_DIR / exe), str(in_path), str(out_path)], check=True)
            o = unpack_cds_output(out_path.read_bytes())
            times_ms.append(float(o["elapsed_ms"]))
            ticks_list.append(int(o["elapsed_ticks"]))
            freq = int(o["timer_freq"])
        outputs[exe] = o
        s_ms = sorted(times_ms)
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
            "median_ticks": int(statistics.median(ticks_list)),
            "timer_freq_hz": freq,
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

    # 1. Binary metadata & SHA-256 receipts
    neon_count, total_insns = count_neon_insns(DIST_DIR / "cds_arm64")
    binaries = {}
    for name in ("cds_arm64", "cds_c", "cds_c_simd"):
        p = DIST_DIR / name
        binaries[name] = {
            "path": f"dist/{name}",
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }
    binaries["cds_arm64"]["neon_insn_count"] = neon_count
    binaries["cds_arm64"]["total_insn_count"] = total_insns

    # 2. Direct math probe vs 50-digit mpmath
    math_probe = run_math_probe()
    print(
        f"[probe] cds_arm64 exp_max_ulp={math_probe['cds_arm64']['exp_max_ulp']:.2f} "
        f"ln_max_ulp={math_probe['cds_arm64']['ln_max_ulp']:.2f}"
    )

    # 3. ISDA Standard Model fixtures
    isda_fixtures = run_isda_fixtures()
    for row in isda_fixtures:
        print(
            f"[isda] {row['name']:26s} | lam5Y={row['hazard_5y_pct']:6.3f}% | "
            f"Upf={row['upfront_5y_pts']:+8.4f}pts | mp_err={row['mpmath_50dps_par_resid']:.2e}"
        )

    # 4. Build full real FRED panel (15,687 curves: 747 days x 7 ratings x 3 recoveries)
    panel = build_empirical_fred_panel(REPO_ROOT / "data" / "raw")
    n_total = int(panel["recovery"].size)
    sched = panel["schedule"]

    # Entity-grouped ordering (recovery, rating, date) — standard portfolio risk grid SoA batching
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

    # Measure Python reference throughput on first 200 real curves
    t_py0 = time.perf_counter()
    for i in range(200):
        price_curve_ref(sched, r_grp[:, i], s_grp[:, i], float(rec_grp[i]), float(cpn_grp[i]), float(notl_grp[i]))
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

    # Also benchmark chronological interleaved layout (all 15,687 curves)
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
    arm64_us = full_grp_res["timings"]["cds_arm64"]["us_per_curve"]

    bench_receipt = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "machine": {
            "cpu": cpu_brand(),
            "arch": platform.machine(),
            "os": platform.platform(),
        },
        "binaries": binaries,
        "math_probe": math_probe,
        "isda_fixtures": isda_fixtures,
        "python_reference": {
            "sample_curves": 200,
            "us_per_curve": py_us_per_curve,
            "est_full_15687_ms": py_est_full_ms,
            "speedup_arm64_vs_python": py_us_per_curve / arm64_us,
        },
        "scaling_grouped": scaling,
        "full_grouped": full_grp_res,
        "full_interleaved": res_int_clean,
    }
    (RES_DIR / "benchmarks.json").write_text(json.dumps(bench_receipt, indent=2) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # 5. Extract Rich Empirical Summary from cds_arm64 Output on 15,687 Real FRED Curves
    # ------------------------------------------------------------------
    latest_date = panel["common_dates"][-1]
    first_date = panel["common_dates"][0]
    rating_order = [r[0] for r in RATING_SERIES]

    latest_40 = []
    recovery_grid = []
    for r_label in rating_order:
        for rec_target in (0.20, 0.40, 0.60):
            # Find index in grouped output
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
                "spreads_bps": [float(s_grp[k, idx] * 1e4) for k in range(5)],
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

    # Daily time series at R=40% for all 7 ratings (747 business days)
    ts_by_rating: dict[str, dict[str, list[object]]] = {}
    summary_stats_by_rating = []
    for r_label in rating_order:
        idxs = [
            idx for idx in range(n_total)
            if ratings_grp[idx] == r_label and abs(recs_grp[idx] - 0.40) < 1e-9
        ]
        # Already sorted by date in grouped ordering!
        d_list = [dates_grp[i] for i in idxs]
        sp5 = [float(s_grp[2, i] * 1e4) for i in idxs]
        lam5 = [float(full_arm64_out["hazard"][2, i] * 100.0) for i in idxs]
        s5 = [float(full_arm64_out["survival"][2, i] * 100.0) for i in idxs]
        upf5 = [float(full_arm64_out["upfront_target"][i] * 100.0) for i in idxs]
        cs01 = [float(full_arm64_out["cs01_parallel"][i]) for i in idxs]
        jtd = [float(full_arm64_out["jtd"][i]) for i in idxs]
        cva = [float(full_arm64_out["cva"][i]) for i in idxs]
        ts_by_rating[r_label] = {
            "dates": d_list,
            "spread_5y_bps": sp5,
            "hazard_5y_pct": lam5,
            "survival_5y_pct": s5,
            "upfront_5y_pts": upf5,
            "cs01_usd": cs01,
            "jtd_usd": jtd,
            "cva_usd": cva,
        }
        i_max = int(np.argmax(lam5))
        i_min = int(np.argmin(lam5))
        summary_stats_by_rating.append({
            "rating": r_label,
            "n_days": len(idxs),
            "mean_spread_5y_bps": float(np.mean(sp5)),
            "mean_hazard_5y_pct": float(np.mean(lam5)),
            "min_hazard_5y_pct": lam5[i_min],
            "min_hazard_date": d_list[i_min],
            "max_hazard_5y_pct": lam5[i_max],
            "max_hazard_date": d_list[i_max],
            "mean_upfront_5y_pts": float(np.mean(upf5)),
            "mean_cs01_usd": float(np.mean(cs01)),
            "mean_cva_usd": float(np.mean(cva)),
        })

    # Equal-weight 7-entity portfolio ($70M total notional, $10M per rating tier) on latest date
    port_cva = sum(r["cva_usd"] for r in latest_40)
    port_cs01 = sum(r["cs01_parallel_usd"] for r in latest_40)
    port_ir01 = sum(r["ir01_parallel_usd"] for r in latest_40)
    port_jtd = sum(r["jtd_usd"] for r in latest_40)

    empirical = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "date_range": [first_date, latest_date],
        "n_trading_days": len(panel["common_dates"]),
        "n_rating_tiers": len(rating_order),
        "recovery_scenarios": [0.20, 0.40, 0.60],
        "n_total_curves": n_total,
        "notional_per_curve_usd": 10_000_000.0,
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
        "timeseries_40_recovery": ts_by_rating,
    }
    (RES_DIR / "empirical_summary.json").write_text(json.dumps(empirical, indent=2) + "\n", encoding="utf-8")
    print(f"[receipts] wrote results/benchmarks.json and results/empirical_summary.json (N={n_total})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
