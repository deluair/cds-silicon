#!/usr/bin/env python3
"""Generate publication-grade matplotlib visuals strictly from JSON receipts.

Outputs:
- assets/header.jpg        (piecewise-constant step hazard banner driven by real FRED curves)
- assets/cds_benchmark.png (4-panel empirical credit risk + Apple Silicon fair benchmark figure)
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
RES_DIR = REPO_ROOT / "results"
WORK_DIR = REPO_ROOT / "data" / "work"
ASSETS_DIR = REPO_ROOT / "assets"


def build_header(emp: dict) -> None:
    """Clean, minimal banner drawing TRUE piecewise-constant step hazard functions."""
    fig = plt.figure(figsize=(14, 4.2), dpi=200)
    fig.patch.set_facecolor("#0B132B")

    ax = fig.add_axes([0.52, 0.14, 0.45, 0.72])
    ax.set_facecolor("#0B132B")

    # Piecewise-constant forward hazard intervals: [0,1], [1,3], [3,5], [5,7], [7,10]
    step_x = np.array([0.0, 1.0, 3.0, 5.0, 7.0, 10.0])
    pillar_x = np.array([1.0, 3.0, 5.0, 7.0, 10.0])
    palette = {
        "AAA": "#64DFDF",
        "BBB": "#48BFE3",
        "BB": "#F4A261",
        "B": "#E76F51",
        "CCC": "#FF595E",
    }
    latest = {r["rating"]: r for r in emp["latest_40_recovery"]}
    for rating, color in palette.items():
        r = latest[rating]
        y = np.array(r["hazards_pct"])
        step_y = np.array([y[0], y[0], y[1], y[2], y[3], y[4]])
        ax.step(step_x, step_y, where="pre", lw=2.2, color=color, label=f"{rating} ({y[2]:.2f}% @ 5Y)")
        ax.scatter(pillar_x, y, s=24, color=color, zorder=4)

    ax.set_yscale("log")
    ax.set_xlim(0.0, 10.25)
    ax.set_ylim(0.5, 85.0)
    ax.set_xticks([0.0, 1.0, 3.0, 5.0, 7.0, 10.0])
    ax.set_xticklabels(["0", "1Y", "3Y", "5Y", "7Y", "10Y"], color="#CBD5E1", fontsize=9.5)
    ax.set_ylabel("Forward Hazard Rate λ(t) [% / yr, log]", color="#CBD5E1", fontsize=9.5)
    ax.tick_params(axis="y", colors="#94A3B8", labelsize=8.5)
    ax.grid(True, which="both", color="#1E293B", lw=0.7, alpha=0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#334155")
    ax.set_title(
        f"Bootstrapped Piecewise-Constant Step Hazards · FRED {emp['date_range'][1]} (R = 40%)",
        color="#E2E8F0",
        fontsize=9.5,
        pad=8,
        loc="left",
    )
    leg = ax.legend(frameon=False, fontsize=8.3, labelcolor="#E2E8F0", loc="upper left", ncol=2)
    for txt in leg.get_texts():
        txt.set_color("#E2E8F0")

    fig.text(0.04, 0.76, "cds-silicon", color="#F8FAFC", fontsize=34, fontweight="bold", family="DejaVu Sans")
    fig.text(
        0.04,
        0.61,
        "Piecewise-Constant Credit Default Swap Engine\nRaw Apple Silicon ARM64 + NEON Machine Code",
        color="#93C5FD",
        fontsize=12.5,
        linespacing=1.4,
        family="DejaVu Sans",
    )
    fig.text(
        0.04,
        0.34,
        "Piecewise-Constant Hazard Bootstrap · Exact Accrual-on-Default\n"
        "Upfront / Running Spread Conversion · CS01 · IR01 · Rec01 · JTD · CVA\n"
        "Standalone Zero-libc ARM64 Mach-O · Par-Bootstrapped H.15 & OAS Panel",
        color="#CBD5E1",
        fontsize=9.8,
        linespacing=1.55,
        family="DejaVu Sans",
    )
    fig.text(
        0.04,
        0.13,
        f"Data: Federal Reserve H.15 Treasury (9 CMT series) & ICE BofA OAS via FRED ({emp['date_range'][0]} to {emp['date_range'][1]})",
        color="#64748B",
        fontsize=8.3,
        family="DejaVu Sans",
    )

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    out = ASSETS_DIR / "header.jpg"
    fig.savefig(out, format="jpeg", dpi=200, pil_kwargs={"quality": 94})
    plt.close(fig)
    print(f"[chart] wrote {out.relative_to(REPO_ROOT)}")


def build_benchmark_figure(bench: dict, emp: dict, ts: dict) -> None:
    """4-panel empirical credit-curve & Apple Silicon fair benchmark figure."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.7,
    })

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.6), dpi=200)
    fig.patch.set_facecolor("#FFFFFF")

    # ------------------------------------------------------------------
    # Panel A: Derived Daily 5Y Bootstrapped Hazard Rate (2023-12-26..2026-12-22)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    series_cfg = [
        ("CCC", "#DC2626", "CCC (HY 500bp)"),
        ("B", "#EA580C", "B (HY 500bp)"),
        ("BB", "#D97706", "BB (HY 500bp)"),
        ("BBB", "#2563EB", "BBB (IG 100bp)"),
        ("AAA", "#0D9488", "AAA (IG 100bp)"),
    ]
    for rating, color, label in series_cfg:
        dates = [datetime.strptime(d, "%Y-%m-%d") for d in ts[rating]["dates"]]
        vals = ts[rating]["hazard_5y_pct"]
        ax.plot(dates, vals, lw=1.6, color=color, label=f"{label}: {vals[-1]:.2f}%")
    ax.set_yscale("log")
    ax.set_ylim(0.45, 70.0)
    ax.set_title("A. Derived Daily 5Y Bootstrapped Hazard λ₅Y (FRED 2023–2026, R = 40%)", fontsize=10.3, fontweight="bold", loc="left", pad=8)
    ax.set_ylabel("5Y Forward Hazard Rate [% / yr, log]", fontsize=9.5)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.tick_params(axis="x", labelsize=8.5)
    ax.tick_params(axis="y", labelsize=8.5)
    ax.grid(True, which="both", alpha=0.65)
    ax.legend(fontsize=8.0, frameon=True, facecolor="#FFFFFF", framealpha=0.9, loc="upper right", ncol=2)

    # ------------------------------------------------------------------
    # Panel B: Rating-Tier Credit Risk Ladder (Latest Date: Upfront, CS01, JTD)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    latest = emp["latest_40_recovery"]
    ratings = [r["rating"] for r in latest]
    x = np.arange(len(ratings))
    cs01_k = [r["cs01_parallel_usd"] / 1000.0 for r in latest]
    jtd_m = [r["jtd_usd"] / 1e6 for r in latest]
    upf_pts = [r["upfront_5y_pts"] for r in latest]

    w = 0.36
    ax.bar(x - w / 2, cs01_k, width=w, color="#1D4ED8", alpha=0.9, label="Parallel CS01 (USD k / bp)")
    ax.bar(x + w / 2, jtd_m, width=w, color="#0F766E", alpha=0.88, label="Buyer JTD (USD M on 10M)")
    ax.set_xticks(x)
    ax.set_xticklabels(ratings, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("CS01 [USD k/bp] & Jump-to-Default [USD M]", fontsize=9.5)
    ax.set_ylim(0, max(max(cs01_k), max(jtd_m)) * 1.28)
    ax.grid(True, axis="y", alpha=0.65)

    ax2 = ax.twinx()
    ax2.plot(x, upf_pts, color="#DC2626", marker="D", lw=2.0, ms=5.5, label="5Y Clean Upfront (pts)")
    ax2.axhline(0.0, color="#94A3B8", lw=0.9, ls="--")
    ax2.set_ylabel("Clean Upfront [% of Notional]", color="#DC2626", fontsize=9.5)
    ax2.tick_params(axis="y", colors="#DC2626", labelsize=8.5)
    ax2.spines["top"].set_visible(False)

    ax.set_title(f"B. Rating Risk Ladder on {emp['date_range'][1]} ($10M Notional, R = 40%)", fontsize=10.3, fontweight="bold", loc="left", pad=8)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8.0, loc="upper left", frameon=True, facecolor="#FFFFFF")

    # ------------------------------------------------------------------
    # Panel C: Recovery-Rate Sensitivity (R = 20%, 40%, 60%) on Latest Date
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    rec_grid = emp["latest_recovery_grid"]
    by_rec = {0.20: [], 0.40: [], 0.60: []}
    surv_by_rec = {0.20: [], 0.40: [], 0.60: []}
    for r_label in ratings:
        for rv in (0.20, 0.40, 0.60):
            row = next(g for g in rec_grid if g["rating"] == r_label and abs(g["recovery"] - rv) < 1e-9)
            by_rec[rv].append(row["hazards_pct"][2])
            surv_by_rec[rv].append(row["survivals_pct"][2])

    w3 = 0.25
    ax.bar(x - w3, by_rec[0.20], width=w3, color="#64748B", label="R = 20% (Subordinated)")
    ax.bar(x,      by_rec[0.40], width=w3, color="#2563EB", label="R = 40% (ISDA Senior)")
    ax.bar(x + w3, by_rec[0.60], width=w3, color="#DC2626", label="R = 60% (Secured / 1L)")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(ratings, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Implied 5Y Forward Hazard λ₅Y [% / yr, log]", fontsize=9.5)
    ax.set_title(f"C. Sticky-Spread Recovery Sensitivity (R = 20/40/60%, {emp['date_range'][1]})", fontsize=10.3, fontweight="bold", loc="left", pad=8)
    ax.grid(True, which="both", axis="y", alpha=0.65)
    ax.legend(fontsize=8.2, frameon=True, facecolor="#FFFFFF", loc="upper left")

    ccc_s20 = surv_by_rec[0.20][-1]
    ccc_s60 = surv_by_rec[0.60][-1]
    ax.annotate(
        f"CCC S(5Y):\nR=20%: {ccc_s20:.1f}%\nR=60%: {ccc_s60:.1f}%",
        xy=(6 + w3, by_rec[0.60][-1]),
        xytext=(3.7, by_rec[0.60][-1] * 0.62),
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FEF2F2", "edgecolor": "#DC2626", "lw": 0.8},
        arrowprops={"arrowstyle": "->", "color": "#DC2626", "lw": 1.1},
    )

    # ------------------------------------------------------------------
    # Panel D: Matched 4-Wide Apple Silicon Hardware Benchmark
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    sc = bench["scaling_grouped"]
    ns = [row["n_curves"] for row in sc]
    t_c = [row["timings"]["cds_c"]["median_ms"] for row in sc]
    t_s = [row["timings"]["cds_c_simd"]["median_ms"] for row in sc]
    t_a = [row["timings"]["cds_arm64"]["median_ms"] for row in sc]

    xp = np.arange(len(ns))
    wb = 0.25
    ax.bar(xp - wb, t_c, width=wb, color="#94A3B8", label="cds_c (Scalar -O3 -fno-vec, libm)")
    ax.bar(xp,      t_s, width=wb, color="#0284C7", label="cds_c_simd (Matched 4-wide NEON -O3)")
    ax.bar(xp + wb, t_a, width=wb, color="#059669", label="cds_arm64 (Raw 4-wide ARM64+NEON)")

    full_g = bench["full_grouped"]
    full_i = bench["full_interleaved"]
    sp_c_g = full_g["speedup_arm64_vs_c"]
    sp_s_g = full_g["speedup_arm64_vs_c_simd"]
    sp_s_i = full_i["speedup_arm64_vs_c_simd"]
    tput = full_g["timings"]["cds_arm64"]["curves_per_sec"] / 1000.0
    ax.annotate(
        f"Grouped: {t_a[-1]:.1f} ms ({sp_s_g:.2f}× NEON-C, {sp_c_g:.2f}× Scalar)\n"
        f"Interleaved: {full_i['timings']['cds_arm64']['median_ms']:.1f} ms ({sp_s_i:.2f}× NEON-C)",
        xy=(xp[-1] + wb, t_a[-1]),
        xytext=(xp[-1] - 0.55, t_c[-1] * 0.80),
        ha="center",
        va="bottom",
        fontsize=7.6,
        fontweight="bold",
        color="#065F46",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#ECFDF5", "edgecolor": "#059669", "lw": 0.9},
        arrowprops={"arrowstyle": "->", "color": "#059669", "lw": 1.2, "connectionstyle": "arc3,rad=-0.2"},
    )

    ax.set_xticks(xp)
    ax.set_xticklabels([f"{n:,}" for n in ns], fontsize=9.0)
    ax.set_xlabel("Real FRED Curves Evaluated (Entity-Grouped Scaling; Interleaved Annotated)", fontsize=8.8)
    ax.set_ylabel("Compute Latency [ms, CNTVCT_EL0 median of 9]", fontsize=9.2)
    ax.set_ylim(0, max(t_c) * 1.28)
    ax.set_title(
        f"D. {bench['machine']['cpu']} Latency ({tput:.0f}k curves/s · {bench['binaries']['cds_arm64']['bytes']:,} B)",
        fontsize=10.3,
        fontweight="bold",
        loc="left",
        pad=8,
    )
    ax.grid(True, axis="y", alpha=0.65)
    ax.legend(fontsize=7.7, frameon=True, facecolor="#FFFFFF", loc="upper left")

    for ax_i in axes.flat:
        ax_i.spines["top"].set_visible(False)
        ax_i.spines["right"].set_visible(False)

    fig.suptitle(
        "cds-silicon: Empirical CDS Credit Risk Grid (FRED 2023–2026) & Matched 4-Wide ARM64+NEON Benchmarks",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = ASSETS_DIR / "cds_benchmark.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"[chart] wrote {out.relative_to(REPO_ROOT)}")


def main() -> int:
    bench = json.loads((RES_DIR / "benchmarks.json").read_text(encoding="utf-8"))
    emp = json.loads((RES_DIR / "empirical_summary.json").read_text(encoding="utf-8"))
    ts = json.loads((WORK_DIR / "empirical_timeseries.json").read_text(encoding="utf-8"))
    build_header(emp)
    build_benchmark_figure(bench, emp, ts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
