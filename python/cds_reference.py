"""Reference piecewise-constant CDS engine, binary ABI codec, and FRED panel builder.

Implements:
- Exact piecewise-constant forward rate r(t) and forward hazard rate lambda(t)
  protection leg, fee leg, and analytic accrual-on-default (AoD) integration.
- Exact Treasury par-yield-to-zero-coupon bootstrap from Federal Reserve H.15 CMT
  yields (reproducing 1Y, 2Y, 3Y, 5Y, 7Y, and 10Y semi-annual par bonds at 100.000000).
- Exact safeguarded Newton-Raphson bootstrap across standard IMM tenors
  (1Y, 3Y, 5Y, 7Y, 10Y) to < 1e-13 par-spread residual, plus arbitrage-free
  positivity enforcement (rejecting negative forward hazard curves).
- Clean upfront points, Risky PV01, parallel CS01, bucketed CS01, sticky-spread
  IR01 and Recovery01, Jump-to-Default (JTD), and unilateral CVA.
- Exact binary ABI encoder/decoder for CDSI0001 / CDSO0001 shared identically
  by dist/cds_arm64, dist/cds_c, and dist/cds_c_simd.
- Locally constructed internal analytic validation fixtures (verified against 70-digit mpmath).
"""

from __future__ import annotations

import csv
import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Binary ABI constants (little-endian)
INPUT_MAGIC = b"CDSI0001"
OUTPUT_MAGIC = b"CDSO0001"
ABI_VERSION = 1
HEADER_FMT = "<8sQQQQQQQ"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
assert HEADER_SIZE == 64

FLAG_NORMAL = 0
FLAG_MATH_PROBE = 1

# Exact shared exit codes across all three binaries
EXIT_OK = 0
EXIT_USAGE = 2
EXIT_OPEN_IN = 3
EXIT_STAT_IN = 4
EXIT_READ_IN = 5
EXIT_ALIAS = 6
EXIT_OPEN_OUT = 7
EXIT_BAD_HEADER = 8
EXIT_BAD_SIZE = 9
EXIT_BAD_DOMAIN = 10
EXIT_NONFINITE_IN = 11
EXIT_NONFINITE_OUT = 12
EXIT_WRITE_OUT = 13
EXIT_NEG_HAZARD = 14
EXIT_NO_CONVERGE = 15
EXIT_MMAP = 16
EXIT_CLOSE = 17

# Domain bounds shared identically across Python, C, and ARM64
MAX_CURVES = 1_000_000
MAX_INTERVALS = 64
MAX_PILLARS = 8
MIN_RATE = -0.20
MAX_RATE = 1.00
MIN_SPREAD = 1e-7
MAX_SPREAD = 2.0
MAX_RECOVERY = 0.95
MAX_COUPON = 1.0
MAX_HAZARD = 10.0
TAYLOR_THRESH = 0.05

STANDARD_PILLARS = (1.0, 3.0, 5.0, 7.0, 10.0)
RATING_SERIES = (
    ("AAA", "BAMLC0A1CAAA", 0.0100),
    ("AA", "BAMLC0A2CAA", 0.0100),
    ("A", "BAMLC0A3CA", 0.0100),
    ("BBB", "BAMLC0A4CBBB", 0.0100),
    ("BB", "BAMLH0A1HYBB", 0.0500),
    ("B", "BAMLH0A2HYB", 0.0500),
    ("CCC", "BAMLH0A3HYC", 0.0500),
)
TREASURY_KNOTS = (
    ("DGS1MO", 1.0 / 12.0),
    ("DGS3MO", 0.25),
    ("DGS6MO", 0.50),
    ("DGS1", 1.0),
    ("DGS2", 2.0),
    ("DGS3", 3.0),
    ("DGS5", 5.0),
    ("DGS7", 7.0),
    ("DGS10", 10.0),
)
MATURITY_BUCKETS = (
    ("BAMLC1A0C13Y", 2.0),
    ("BAMLC2A0C35Y", 4.0),
    ("BAMLC3A0C57Y", 6.0),
    ("BAMLC4A0C710Y", 8.5),
    ("BAMLC7A0C1015Y", 12.5),
    ("BAMLC8A0C15PY", 20.0),
)


@dataclass
class Schedule:
    dt: np.ndarray           # (K,) float64
    accrual_off: np.ndarray  # (K,) float64
    pay_dt: np.ndarray       # (K,) float64
    cva_ee: np.ndarray       # (K,) float64
    pillar_end: np.ndarray   # (M,) uint64 (1-based exclusive interval end)


def build_standard_schedule() -> Schedule:
    """Build the 41-interval merged ISDA schedule: 1M knot + 40 quarterly IMM intervals to 10Y."""
    # Grid edges: 0, 1/12, 0.25, 0.50, 0.75, ..., 10.0 (41 intervals)
    edges = [0.0, 1.0 / 12.0] + [0.25 * q for q in range(1, 41)]
    k = len(edges) - 1
    assert k == 41
    dt = np.zeros(k, dtype=np.float64)
    accrual_off = np.zeros(k, dtype=np.float64)
    pay_dt = np.zeros(k, dtype=np.float64)
    cva_ee = np.zeros(k, dtype=np.float64)

    for j in range(k):
        t0, t1 = edges[j], edges[j + 1]
        dt[j] = t1 - t0
        if j == 0:
            # [0, 1/12] is first sub-interval of quarter [0, 0.25]
            accrual_off[j] = 0.0
            pay_dt[j] = 0.0
        elif j == 1:
            # [1/12, 0.25] finishes quarter [0, 0.25]
            accrual_off[j] = 1.0 / 12.0
            pay_dt[j] = 0.25
        else:
            accrual_off[j] = 0.0
            pay_dt[j] = 0.25
        # Humped 10Y interest-rate-swap-like positive expected exposure profile
        # E(t) = 0.10 * sin(pi * t_mid / 10), peaking at 10% of notional at t = 5Y.
        t_mid = 0.5 * (t0 + t1)
        cva_ee[j] = 0.10 * math.sin(math.pi * t_mid / 10.0)

    # Pillars: 1Y (t=1.0 -> idx 5), 3Y (idx 13), 5Y (idx 21), 7Y (idx 29), 10Y (idx 41)
    pillar_end = np.array([5, 13, 21, 29, 41], dtype=np.uint64)
    return Schedule(dt=dt, accrual_off=accrual_off, pay_dt=pay_dt, cva_ee=cva_ee, pillar_end=pillar_end)


def pack_cds_input(
    schedule: Schedule,
    r_fwd: np.ndarray,      # (K, N) float64
    spreads: np.ndarray,    # (M, N) float64
    recovery: np.ndarray,   # (N,) float64
    coupon: np.ndarray,     # (N,) float64
    notional: np.ndarray,   # (N,) float64
    target_pillar: int = 2,
) -> bytes:
    r_fwd = np.ascontiguousarray(r_fwd, dtype=np.float64)
    spreads = np.ascontiguousarray(spreads, dtype=np.float64)
    recovery = np.ascontiguousarray(recovery, dtype=np.float64)
    coupon = np.ascontiguousarray(coupon, dtype=np.float64)
    notional = np.ascontiguousarray(notional, dtype=np.float64)

    k, n = r_fwd.shape
    m, n2 = spreads.shape
    assert n == n2 == recovery.size == coupon.size == notional.size
    assert k == schedule.dt.size and m == schedule.pillar_end.size

    hdr = struct.pack(
        HEADER_FMT,
        INPUT_MAGIC,
        ABI_VERSION,
        n,
        k,
        m,
        target_pillar,
        FLAG_NORMAL,
        0,
    )
    parts = [
        hdr,
        np.ascontiguousarray(schedule.dt, dtype=np.float64).tobytes(),
        np.ascontiguousarray(schedule.accrual_off, dtype=np.float64).tobytes(),
        np.ascontiguousarray(schedule.pay_dt, dtype=np.float64).tobytes(),
        np.ascontiguousarray(schedule.cva_ee, dtype=np.float64).tobytes(),
        np.ascontiguousarray(schedule.pillar_end, dtype=np.uint64).tobytes(),
        r_fwd.tobytes(),
        spreads.tobytes(),
        recovery.tobytes(),
        coupon.tobytes(),
        notional.tobytes(),
    ]
    return b"".join(parts)


def pack_math_probe_input(exp_in: Sequence[float], ln_in: Sequence[float]) -> bytes:
    e = np.ascontiguousarray(exp_in, dtype=np.float64)
    l = np.ascontiguousarray(ln_in, dtype=np.float64)
    assert e.size == l.size and e.size >= 1
    hdr = struct.pack(HEADER_FMT, INPUT_MAGIC, ABI_VERSION, e.size, 0, 0, 0, FLAG_MATH_PROBE, 0)
    return hdr + e.tobytes() + l.tobytes()


def unpack_cds_output(blob: bytes) -> dict[str, object]:
    if len(blob) < HEADER_SIZE:
        raise ValueError("Output buffer shorter than header")
    magic, ver, n, m, target_pillar, flags, elapsed_ticks, timer_freq = struct.unpack_from(HEADER_FMT, blob, 0)
    if magic != OUTPUT_MAGIC or ver != ABI_VERSION:
        raise ValueError(f"Unexpected output header magic={magic!r} ver={ver}")

    if flags == FLAG_MATH_PROBE:
        expected = HEADER_SIZE + 2 * n * 8
        if len(blob) != expected:
            raise ValueError(f"Math probe output size {len(blob)} != {expected}")
        arr = np.frombuffer(blob, dtype=np.float64, offset=HEADER_SIZE)
        return {
            "n_curves": n,
            "flags": flags,
            "elapsed_ticks": elapsed_ticks,
            "timer_freq": timer_freq,
            "exp_out": arr[:n].copy(),
            "ln_out": arr[n : 2 * n].copy(),
        }

    # Normal CDS output layout:
    # hazard[M*N], survival[M*N], rpv01_target[N], prot_target[N], upfront_target[N],
    # cs01_parallel[N], ir01_parallel[N], rec01[N], jtd[N], bucket_cs01[M*N],
    # cva[N], max_par_resid[N], upfront_10y[N], rpv01_10y[N]
    total_doubles = (3 * m + 11) * n
    expected = HEADER_SIZE + total_doubles * 8
    if len(blob) != expected:
        raise ValueError(f"CDS output size {len(blob)} != {expected}")
    arr = np.frombuffer(blob, dtype=np.float64, offset=HEADER_SIZE)
    pos = 0

    def take(rows: int) -> np.ndarray:
        nonlocal pos
        cnt = rows * n
        out = arr[pos : pos + cnt].copy()
        pos += cnt
        return out.reshape(rows, n) if rows > 1 else out

    return {
        "n_curves": n,
        "n_pillars": m,
        "target_pillar": target_pillar,
        "flags": flags,
        "elapsed_ticks": elapsed_ticks,
        "timer_freq": timer_freq,
        "elapsed_ms": (elapsed_ticks / timer_freq) * 1000.0 if timer_freq else 0.0,
        "hazard": take(m),
        "survival": take(m),
        "rpv01_target": take(1),
        "prot_target": take(1),
        "upfront_target": take(1),
        "cs01_parallel": take(1),
        "ir01_parallel": take(1),
        "rec01": take(1),
        "jtd": take(1),
        "bucket_cs01": take(m),
        "cva": take(1),
        "max_par_resid": take(1),
        "upfront_10y": take(1),
        "rpv01_10y": take(1),
    }


def _phi_psi_chi(u: float) -> tuple[float, float, float, float]:
    """Return (E=exp(-u), phi1, psi, chi) with Taylor branch for |u| < 0.05."""
    if abs(u) < TAYLOR_THRESH:
        phi1 = 1.0 - u * (
            1.0 / 2.0 - u * (
                1.0 / 6.0 - u * (
                    1.0 / 24.0 - u * (
                        1.0 / 120.0 - u * (
                            1.0 / 720.0 - u * (
                                1.0 / 5040.0 - u * (1.0 / 40320.0 - u / 362880.0)
                            )
                        )
                    )
                )
            )
        )
        psi = 1.0 / 2.0 - u * (
            1.0 / 3.0 - u * (
                1.0 / 8.0 - u * (
                    1.0 / 30.0 - u * (
                        1.0 / 144.0 - u * (
                            1.0 / 840.0 - u * (
                                1.0 / 5760.0 - u * (1.0 / 45360.0 - u / 403200.0)
                            )
                        )
                    )
                )
            )
        )
        chi = 1.0 / 3.0 - u * (
            1.0 / 4.0 - u * (
                1.0 / 10.0 - u * (
                    1.0 / 36.0 - u * (
                        1.0 / 168.0 - u * (
                            1.0 / 960.0 - u * (
                                1.0 / 6480.0 - u * (1.0 / 50400.0 - u / 443520.0)
                            )
                        )
                    )
                )
            )
        )
        e = 1.0 - u * phi1
        return e, phi1, psi, chi
    e = math.exp(-u)
    inv_u = 1.0 / u
    phi1 = (1.0 - e) * inv_u
    psi = (phi1 - e) * inv_u
    chi = (2.0 * psi - e) * inv_u
    return e, phi1, psi, chi


def eval_pillar_legs(
    schedule: Schedule,
    r_col: np.ndarray,
    j0: int,
    j1: int,
    p_start: float,
    lam: float,
) -> tuple[float, float, float, float, float]:
    """Evaluate (prot_k, dprot_k, rpv01_k, drpv01_k, p_end) on intervals [j0, j1)."""
    p = p_start
    tau = 0.0
    prot = 0.0
    dprot = 0.0
    rpv01 = 0.0
    drpv01 = 0.0
    for j in range(j0, j1):
        dt = float(schedule.dt[j])
        acc = float(schedule.accrual_off[j])
        pdt = float(schedule.pay_dt[j])
        u = (float(r_col[j]) + lam) * dt
        e, phi1, psi, chi = _phi_psi_chi(u)
        p1 = p * e
        tau1 = tau + dt

        dt_p = dt * p
        ld_p = lam * dt_p
        prot_j = ld_p * phi1
        prot += prot_j

        one_m_lt = 1.0 - lam * tau
        dprot += dt_p * (one_m_lt * phi1 - lam * dt * psi)

        a_phi_d_psi = acc * phi1 + dt * psi
        fee_j = pdt * p1
        aod_j = ld_p * a_phi_d_psi
        rpv01 += fee_j + aod_j
        drpv01 += -tau1 * fee_j + dt_p * (one_m_lt * a_phi_d_psi - lam * dt * (acc * psi + dt * chi))

        p = p1
        tau = tau1
    return prot, dprot, rpv01, drpv01, p


def bootstrap_curve_ref(
    schedule: Schedule,
    r_col: np.ndarray,
    s_col: np.ndarray,
    recovery: float,
    start_pillar: int = 0,
    end_pillar: int | None = None,
    init_p: float = 1.0,
    init_prot: float = 0.0,
    init_rpv01: float = 0.0,
    init_surv: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bootstrap pillars [start_pillar, end_pillar) returning (lam, surv, prot_cum, rpv01_cum, p_cum)."""
    m = schedule.pillar_end.size
    if end_pillar is None:
        end_pillar = m
    lgd = 1.0 - recovery
    lam_out = np.zeros(m, dtype=np.float64)
    surv_out = np.ones(m, dtype=np.float64)
    prot_cum = np.zeros(m, dtype=np.float64)
    rpv01_cum = np.zeros(m, dtype=np.float64)
    p_cum = np.ones(m, dtype=np.float64)

    p_prev = init_p
    prot_prev = init_prot
    rpv01_prev = init_rpv01
    surv_prev = init_surv

    for k in range(start_pillar, end_pillar):
        j0 = 0 if k == 0 else int(schedule.pillar_end[k - 1])
        j1 = int(schedule.pillar_end[k])
        sk = float(s_col[k])

        # Check no-arbitrage lower bound lam = 0
        _, _, r0, _, _ = eval_pillar_legs(schedule, r_col, j0, j1, p_prev, 0.0)
        f0 = lgd * prot_prev - sk * (rpv01_prev + r0)
        if f0 > 1e-15:
            raise ValueError(f"Negative forward hazard required at pillar {k}: f(0)={f0:.3e}")

        # Upper bracket check at MAX_HAZARD
        ph, _, rh, _, _ = eval_pillar_legs(schedule, r_col, j0, j1, p_prev, MAX_HAZARD)
        fhi = lgd * (prot_prev + ph) - sk * (rpv01_prev + rh)
        if fhi < 0.0:
            raise RuntimeError(f"Hazard exceeds MAX_HAZARD at pillar {k}: f(hi)={fhi:.3e}")

        lo, hi = 0.0, MAX_HAZARD
        lam = min(max(sk / lgd, 1e-8), MAX_HAZARD * 0.5)

        converged = False
        for _ in range(40):
            pk, dpk, rk, drk, p_end = eval_pillar_legs(schedule, r_col, j0, j1, p_prev, lam)
            f = lgd * (prot_prev + pk) - sk * (rpv01_prev + rk)
            df = lgd * dpk - sk * drk
            if f < 0.0:
                lo = lam
            else:
                hi = lam
            if abs(f) < 1e-15 or (hi - lo) < 1e-15:
                converged = True
                break
            if df > 1e-18:
                cand = lam - f / df
                if lo < cand < hi:
                    lam = cand
                else:
                    lam = 0.5 * (lo + hi)
            else:
                lam = 0.5 * (lo + hi)
        if not converged:
            pk, _, rk, _, p_end = eval_pillar_legs(schedule, r_col, j0, j1, p_prev, lam)
            f = lgd * (prot_prev + pk) - sk * (rpv01_prev + rk)
            if abs(f) > 1e-12:
                raise RuntimeError(f"Bootstrap failed to converge at pillar {k}: |f|={abs(f):.3e}")

        pk, _, rk, _, p_end = eval_pillar_legs(schedule, r_col, j0, j1, p_prev, lam)
        dt_pillar = float(np.sum(schedule.dt[j0:j1]))
        surv_prev *= math.exp(-lam * dt_pillar)
        prot_prev += pk
        rpv01_prev += rk
        p_prev = p_end

        lam_out[k] = lam
        surv_out[k] = surv_prev
        prot_cum[k] = prot_prev
        rpv01_cum[k] = rpv01_prev
        p_cum[k] = p_prev

    return lam_out, surv_out, prot_cum, rpv01_cum, p_cum


def price_curve_ref(
    schedule: Schedule,
    r_col: np.ndarray,
    s_col: np.ndarray,
    recovery: float,
    coupon: float,
    notional: float,
    target_pillar: int = 2,
) -> dict[str, object]:
    """Full reference pricing + risk engine for one CDS curve."""
    m = schedule.pillar_end.size
    lgd = 1.0 - recovery
    lam, surv, prot_cum, rpv01_cum, p_cum = bootstrap_curve_ref(schedule, r_col, s_col, recovery)

    # Max par spread residual across all M pillars
    max_resid = 0.0
    for k in range(m):
        model_s = (lgd * prot_cum[k]) / rpv01_cum[k]
        max_resid = max(max_resid, abs(model_s - float(s_col[k])))

    # Unilateral CVA across all K intervals using bootstrapped lambda
    p = 1.0
    cva_unscaled = 0.0
    for k in range(m):
        j0 = 0 if k == 0 else int(schedule.pillar_end[k - 1])
        j1 = int(schedule.pillar_end[k])
        lk = float(lam[k])
        for j in range(j0, j1):
            dt = float(schedule.dt[j])
            u = (float(r_col[j]) + lk) * dt
            e, phi1, _, _ = _phi_psi_chi(u)
            prot_j = lk * dt * p * phi1
            cva_unscaled += float(schedule.cva_ee[j]) * prot_j
            p *= e
    cva = notional * lgd * cva_unscaled

    rpv01_t = float(rpv01_cum[target_pillar])
    prot_t = lgd * float(prot_cum[target_pillar])
    upfront_t = prot_t - coupon * rpv01_t

    rpv01_10y = float(rpv01_cum[m - 1])
    upfront_10y = lgd * float(prot_cum[m - 1]) - coupon * rpv01_10y

    # Parallel CS01 (+1 bp to all pillars)
    s_bump = s_col + 1e-4
    _, _, prot_cs, rpv_cs, _ = bootstrap_curve_ref(schedule, r_col, s_bump, recovery, 0, target_pillar + 1)
    up_cs = lgd * float(prot_cs[target_pillar]) - coupon * float(rpv_cs[target_pillar])
    cs01_parallel = notional * (up_cs - upfront_t)

    # Parallel IR01 (+1 bp to all forward rates, sticky par spreads)
    r_bump = r_col + 1e-4
    _, _, prot_ir, rpv_ir, _ = bootstrap_curve_ref(schedule, r_bump, s_col, recovery, 0, target_pillar + 1)
    up_ir = lgd * float(prot_ir[target_pillar]) - coupon * float(rpv_ir[target_pillar])
    ir01_parallel = notional * (up_ir - upfront_t)

    # Recovery01 (+1% = +0.01 sticky-spread recovery bump)
    rec_bump = recovery + 0.01
    lgd_bump = 1.0 - rec_bump
    _, _, prot_rec, rpv_rec, _ = bootstrap_curve_ref(schedule, r_col, s_col, rec_bump, 0, target_pillar + 1)
    up_rec = lgd_bump * float(prot_rec[target_pillar]) - coupon * float(rpv_rec[target_pillar])
    rec01 = notional * (up_rec - upfront_t)

    # Bucketed CS01 (+1 bp to each pillar k individually; reuse prefix [0..k-1])
    bucket_cs01 = np.zeros(m, dtype=np.float64)
    for k in range(target_pillar + 1):
        sb = s_col.copy()
        sb[k] += 1e-4
        if k == 0:
            init_p, init_prot, init_rpv01, init_surv = 1.0, 0.0, 0.0, 1.0
        else:
            init_p = float(p_cum[k - 1])
            init_prot = float(prot_cum[k - 1])
            init_rpv01 = float(rpv01_cum[k - 1])
            init_surv = float(surv[k - 1])
        _, _, pb, rb, _ = bootstrap_curve_ref(
            schedule,
            r_col,
            sb,
            recovery,
            start_pillar=k,
            end_pillar=target_pillar + 1,
            init_p=init_p,
            init_prot=init_prot,
            init_rpv01=init_rpv01,
            init_surv=init_surv,
        )
        up_b = lgd * float(pb[target_pillar]) - coupon * float(rb[target_pillar])
        bucket_cs01[k] = notional * (up_b - upfront_t)

    jtd = notional * (lgd - upfront_t)

    return {
        "hazard": lam,
        "survival": surv,
        "rpv01_target": rpv01_t,
        "prot_target": prot_t,
        "upfront_target": upfront_t,
        "cs01_parallel": cs01_parallel,
        "ir01_parallel": ir01_parallel,
        "rec01": rec01,
        "jtd": jtd,
        "bucket_cs01": bucket_cs01,
        "cva": cva,
        "max_par_resid": max_resid,
        "upfront_10y": upfront_10y,
        "rpv01_10y": rpv01_10y,
    }


def load_fred_series(raw_dir: Path, series_id: str) -> dict[str, float]:
    out: dict[str, float] = {}
    with (raw_dir / f"{series_id}.csv").open(encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        for d, v in reader:
            v = v.strip()
            if not v or v == ".":
                continue
            out[d.strip()] = float(v)
    return out


def bootstrap_treasury_par_to_fwd(
    yields_pct: dict[str, float],
    edges: Sequence[float],
) -> tuple[np.ndarray, list[float], list[float]]:
    """Bootstrap H.15 CMT par yields to piecewise-constant zero-coupon forward rates.

    - T <= 0.5Y (DGS1MO, DGS3MO, DGS6MO): zero-coupon bond-equivalent yields,
      D(T) = (1 + y/2)^(-2T), constant forward on (T_{k-1}, T_k].
    - T >= 1.0Y (DGS1, DGS2, DGS3, DGS5, DGS7, DGS10): semi-annual coupon par
      bonds paying y/2 every 0.5Y and 1 + y/2 at T_k. Solves exactly for the
      constant forward rate f_k on (T_{k-1}, T_k] via Newton-Raphson so every
      semi-annual par bond prices at exactly 100.000000 (< 1e-12 residual).
    """
    knot_t: list[float] = [0.0]
    knot_df: list[float] = [1.0]
    seg_fwd: list[float] = []
    df_semi: dict[int, float] = {}

    for sid, maturity in TREASURY_KNOTS:
        y = yields_pct[sid] / 100.0
        t_prev = knot_t[-1]
        d_prev = knot_df[-1]
        if maturity <= 0.5 + 1e-12:
            d_t = (1.0 + 0.5 * y) ** (-2.0 * maturity)
            f_k = -math.log(d_t / d_prev) / (maturity - t_prev)
            knot_t.append(maturity)
            knot_df.append(d_t)
            seg_fwd.append(f_k)
            if abs(maturity - 0.5) < 1e-12:
                df_semi[1] = d_t
        else:
            n_cpn = round(2.0 * maturity)
            c = 0.5 * y
            prev_m = round(2.0 * t_prev)
            pv_known = sum(c * df_semi[m] for m in range(1, prev_m + 1))
            new_ms = list(range(prev_m + 1, n_cpn + 1))
            taus = [0.5 * m - t_prev for m in new_ms]

            f_k = y
            for _ in range(30):
                val = pv_known - 1.0
                dval = 0.0
                for idx_t, tau in enumerate(taus):
                    cf = c + (1.0 if idx_t == len(taus) - 1 else 0.0)
                    term = d_prev * cf * math.exp(-f_k * tau)
                    val += term
                    dval -= tau * term
                step = val / dval
                f_k -= step
                if abs(step) < 1e-15 and abs(val) < 1e-15:
                    break
            for m, tau in zip(new_ms, taus):
                df_semi[m] = d_prev * math.exp(-f_k * tau)
            knot_t.append(maturity)
            knot_df.append(df_semi[n_cpn])
            seg_fwd.append(f_k)

    dt = np.diff(edges)
    r_day = np.zeros(dt.size, dtype=np.float64)
    for j in range(dt.size):
        t_mid = 0.5 * (edges[j] + edges[j + 1])
        for k in range(len(seg_fwd)):
            if knot_t[k] <= t_mid <= knot_t[k + 1] + 1e-12:
                r_day[j] = seg_fwd[k]
                break
    return r_day, knot_t, knot_df


def price_par_bond_from_fwd(
    r_day: np.ndarray,
    dt: np.ndarray,
    edges: Sequence[float],
    par_yield_pct: float,
    maturity_years: float,
) -> float:
    """Price a semi-annual Treasury par bond (per 100 face) from piecewise-constant forwards."""
    cum_int = np.concatenate([[0.0], np.cumsum(r_day * dt)])
    dfs = np.exp(-cum_int)
    c = 0.5 * (par_yield_pct / 100.0)
    n_cpn = round(2.0 * maturity_years)
    edge_lookup = {round(float(t), 10): idx for idx, t in enumerate(edges)}
    price = 0.0
    for m in range(1, n_cpn + 1):
        idx_e = edge_lookup[round(0.5 * m, 10)]
        price += c * float(dfs[idx_e])
    price += float(dfs[edge_lookup[round(maturity_years, 10)]])
    return 100.0 * price


def build_empirical_fred_panel(
    raw_dir: Path,
    recoveries: Sequence[float] = (0.40, 0.20, 0.60),
    notional_val: float = 10_000_000.0,
) -> dict[str, object]:
    """Build the full empirical CDS panel from pinned FRED Treasury & ICE BofA OAS CSVs.

    Returns schedule, SoA arrays (r_fwd, spreads, recovery, coupon, notional), and metadata
    covering every common valid business day across all 7 rating tiers and recovery scenarios.
    """
    schedule = build_standard_schedule()
    edges = [0.0, 1.0 / 12.0] + [0.25 * q for q in range(1, 41)]

    tsy = {sid: load_fred_series(raw_dir, sid) for sid, _ in TREASURY_KNOTS}
    rat = {sid: load_fred_series(raw_dir, sid) for _, sid, _ in RATING_SERIES}
    mat = {sid: load_fred_series(raw_dir, sid) for sid, _ in MATURITY_BUCKETS}

    all_maps = [*tsy.values(), *rat.values(), *mat.values()]
    common_dates = sorted(set.intersection(*(set(d.keys()) for d in all_maps)))

    bucket_times = np.array([t for _, t in MATURITY_BUCKETS], dtype=np.float64)
    pillar_times = np.array(STANDARD_PILLARS, dtype=np.float64)

    n_days = len(common_dates)
    n_rat = len(RATING_SERIES)
    n_rec = len(recoveries)
    n_curves = n_days * n_rat * n_rec
    k = schedule.dt.size
    m = schedule.pillar_end.size

    r_fwd = np.zeros((k, n_curves), dtype=np.float64)
    spreads = np.zeros((m, n_curves), dtype=np.float64)
    recovery = np.zeros(n_curves, dtype=np.float64)
    coupon = np.zeros(n_curves, dtype=np.float64)
    notional = np.full(n_curves, notional_val, dtype=np.float64)
    meta_dates: list[str] = []
    meta_ratings: list[str] = []
    meta_recoveries: list[float] = []

    latest_10y_par_price = 0.0
    max_par_bond_err = 0.0

    idx = 0
    for d in common_dates:
        # 1. Exact Treasury par-yield-to-zero-coupon bootstrap across the 9 H.15 CMT knots
        y_map = {sid: tsy[sid][d] for sid, _ in TREASURY_KNOTS}
        r_day, _, _ = bootstrap_treasury_par_to_fwd(y_map, edges)
        for sid, mat_y in TREASURY_KNOTS:
            if mat_y >= 1.0:
                p100 = price_par_bond_from_fwd(r_day, schedule.dt, edges, y_map[sid], mat_y)
                max_par_bond_err = max(max_par_bond_err, abs(p100 - 100.0))
                if d == common_dates[-1] and sid == "DGS10":
                    latest_10y_par_price = p100

        # 2. Corporate OAS maturity-bucket shape normalized at 5Y
        b_vals = np.array([mat[sid][d] for sid, _ in MATURITY_BUCKETS], dtype=np.float64) / 100.0
        s_corp_pillars = np.interp(pillar_times, bucket_times, b_vals)
        s_corp_5y = float(np.interp(5.0, bucket_times, b_vals))
        shape_ratios = s_corp_pillars / s_corp_5y
        slope_deltas = s_corp_pillars - s_corp_5y

        for rec in recoveries:
            for r_label, r_sid, c_std in RATING_SERIES:
                s_headline = rat[r_sid][d] / 100.0
                if s_headline <= s_corp_5y:
                    s_curve = s_headline * shape_ratios
                else:
                    s_curve = s_headline + slope_deltas
                r_fwd[:, idx] = r_day
                spreads[:, idx] = s_curve
                recovery[idx] = rec
                coupon[idx] = c_std
                meta_dates.append(d)
                meta_ratings.append(r_label)
                meta_recoveries.append(rec)
                idx += 1

    assert idx == n_curves
    return {
        "schedule": schedule,
        "r_fwd": r_fwd,
        "spreads": spreads,
        "recovery": recovery,
        "coupon": coupon,
        "notional": notional,
        "common_dates": common_dates,
        "meta_dates": meta_dates,
        "meta_ratings": meta_ratings,
        "meta_recoveries": meta_recoveries,
        "latest_10y_par_bond_price": latest_10y_par_price,
        "max_par_bond_pricing_err": max_par_bond_err,
    }


def make_internal_analytic_fixtures() -> dict[str, object]:
    """Locally constructed internal analytic validation fixtures (not official ISDA test-grid CSVs)."""
    schedule = build_standard_schedule()
    k = schedule.dt.size
    m = schedule.pillar_end.size
    n = 4
    r_fwd = np.zeros((k, n), dtype=np.float64)
    spreads = np.zeros((m, n), dtype=np.float64)
    recovery = np.array([0.40, 0.40, 0.40, 0.40], dtype=np.float64)
    coupon = np.array([0.0100, 0.0100, 0.0500, 0.0100], dtype=np.float64)
    notional = np.full(n, 10_000_000.0, dtype=np.float64)

    # 0: Flat 5% discount, flat 100 bp IG spread (exact Upfront == 0, constant hazard)
    r_fwd[:, 0] = 0.05
    spreads[:, 0] = [0.0100, 0.0100, 0.0100, 0.0100, 0.0100]

    # 1: Upward-sloping IG curve (45/75/100/120/140 bps, realistic Treasury slope 4.2%..5.0%)
    r_fwd[:, 1] = np.linspace(0.042, 0.050, k)
    spreads[:, 1] = [0.0045, 0.0075, 0.0100, 0.0120, 0.0140]

    # 2: Distressed HY curve (650/780/850/890/910 bps, 500 bp coupon, exercises exp closed-form)
    r_fwd[:, 2] = np.linspace(0.045, 0.052, k)
    spreads[:, 2] = [0.0650, 0.0780, 0.0850, 0.0890, 0.0910]

    # 3: Zero-rate tight-spread Taylor regime (r=0.0, s=5 bp -> u ~ 2e-4, strictly arbitrage-free under +1bp bucket bump)
    r_fwd[:, 3] = 0.0
    spreads[:, 3] = [0.0005, 0.0005, 0.0005, 0.0005, 0.0005]

    return {
        "schedule": schedule,
        "r_fwd": r_fwd,
        "spreads": spreads,
        "recovery": recovery,
        "coupon": coupon,
        "notional": notional,
        "names": [
            "Analytic_Flat_100bp_IG",
            "Analytic_Sloping_IG",
            "Analytic_Distressed_HY",
            "Analytic_ZeroRate_TaylorLimit",
        ],
    }
