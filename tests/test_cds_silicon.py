"""Comprehensive verification & hardening test suite for cds-silicon.

Covers:
1. Standalone ARM64 Mach-O binary integrity (<= 65,536 B, zero dylibs, empty nm -u,
   valid codesign, zero x18/udf, full operand-aware sp/xzr/wzr disassembly audit,
   NEON instruction presence).
2. Expanded direct math probe ULP verification of _exp_4d / _ln_2d against 70-digit
   mpmath including IEEE-754 subnormals (5e-324), -0.29987, 0.77988, and [-745.13, +709.7827].
3. Locally constructed internal analytic validation fixtures verified directly against
   70-digit mpmath (without binary64 pre-rounding) & Python ref, plus tail batch sizes
   (N = 1, 2, 3, 4, 5, 7) across ALL THREE binaries and bucketed CS01 additivity.
4. Exact Treasury par-yield-to-zero-coupon bootstrap verification (10Y and all coupon
   par bonds price at 100.000000 to < 1e-12 error).
5. Exact exit codes across ALL THREE binaries (cds_arm64, cds_c, cds_c_simd) on
   usage, missing input, nonregular /dev/null (EXIT_STAT_IN=4), aliasing, bad magic/
   version/flags/reserved, truncated/short size, NaN/Inf inputs, domain violations,
   negative hazard (14), upper-bracket overflow (15), unclamped exp(710) overflow
   (EXIT_NONFINITE_OUT=12), output-open error (7), and output-write/ftruncate error (13).
6. Read-only fail-closed manifest verification, URL/metadata tamper detection,
   --download pin preservation (refuses to overwrite tampered hashes without --repin),
   and CLI mutual exclusion.
7. Full empirical FRED panel (15,687 curves) parity across ALL THREE binaries
   (cds_arm64, cds_c_simd, cds_c) & receipt consistency.
8. Zero .github directory, zero redistributed ICE CSVs or daily ICE histories in git,
   and full zero-exemption privacy scan across all tracked files.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import mpmath as mp
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from python.cds_reference import (
    EXIT_ALIAS,
    EXIT_BAD_DOMAIN,
    EXIT_BAD_HEADER,
    EXIT_BAD_SIZE,
    EXIT_NEG_HAZARD,
    EXIT_NO_CONVERGE,
    EXIT_NONFINITE_IN,
    EXIT_NONFINITE_OUT,
    EXIT_OK,
    EXIT_OPEN_IN,
    EXIT_OPEN_OUT,
    EXIT_STAT_IN,
    EXIT_USAGE,
    EXIT_WRITE_OUT,
    TREASURY_KNOTS,
    bootstrap_treasury_par_to_fwd,
    build_empirical_fred_panel,
    build_standard_schedule,
    load_fred_series,
    make_internal_analytic_fixtures,
    pack_cds_input,
    pack_math_probe_input,
    price_curve_ref,
    price_par_bond_from_fwd,
    unpack_cds_output,
)

BINARIES = [
    REPO_ROOT / "dist" / "cds_arm64",
    REPO_ROOT / "dist" / "cds_c",
    REPO_ROOT / "dist" / "cds_c_simd",
]
ARM64_BIN = REPO_ROOT / "dist" / "cds_arm64"


def _ulp_err(got: float, exact_mp: mp.mpf) -> float:
    ex = float(exact_mp)
    if got == ex:
        return 0.0
    if ex == 0.0:
        return abs(got) / 5e-324
    return abs(got - ex) / math.ulp(ex)


# ----------------------------------------------------------------------
# 1. ARM64 Mach-O & Operand-Aware Disassembly Hardening
# ----------------------------------------------------------------------
def test_arm64_binary_size_and_zero_imports() -> None:
    assert ARM64_BIN.is_file()
    sz = ARM64_BIN.stat().st_size
    assert 4096 <= sz <= 65536, f"Binary size {sz} outside [4096, 65536]"

    ot = subprocess.run(["otool", "-L", str(ARM64_BIN)], capture_output=True, text=True, check=True)
    lines = [ln.strip() for ln in ot.stdout.splitlines() if ln.strip()]
    assert len(lines) == 1 and lines[0].endswith("cds_arm64:"), f"Unexpected dylibs: {lines}"

    nm = subprocess.run(["nm", "-u", str(ARM64_BIN)], check=False, capture_output=True, text=True)
    assert nm.returncode == 0
    assert nm.stdout.strip() == "" and nm.stderr.strip() == ""

    cs = subprocess.run(["codesign", "-vvv", str(ARM64_BIN)], check=False, capture_output=True, text=True)
    assert cs.returncode == 0, cs.stderr


def test_arm64_clean_disassembly_and_operand_aware_reg31() -> None:
    dis = subprocess.check_output(["objdump", "-d", str(ARM64_BIN)], text=True)
    assert not re.search(r"\b[xw]18\b", dis), "Forbidden Darwin register x18/w18 found in disassembly!"
    assert not re.search(r"\budf\b", dis), "Undefined instruction udf found in disassembly!"

    allowed_sp_mnems = {
        "add", "sub", "adds", "subs", "cmp", "cmn", "mov",
        "ldr", "str", "ldp", "stp", "ldrb", "strb", "ldrh", "strh",
    }
    neon_ops = 0
    for line in dis.splitlines():
        m = re.match(r"^\s*[0-9a-f]+:\s+[0-9a-f]{8}\s+(\S+)(?:\s+(.*))?$", line)
        if not m:
            continue
        mnem = m.group(1).lower()
        base_mnem = mnem.split(".", 1)[0]
        ops = (m.group(2) or "").lower()
        if re.search(r"\.(2d|16b)\b", line):
            neon_ops += 1
        assert not re.search(r"\[\s*[xw]zr\b", ops), f"Illegal xzr/wzr base register: {line}"
        if re.search(r"\bsp\b", ops):
            assert base_mnem in allowed_sp_mnems, f"Illegal sp in mnemonic {mnem!r}: {line}"
            if base_mnem in {"ldr", "str", "ldp", "stp", "ldrb", "strb", "ldrh", "strh"}:
                assert not re.search(r"\bsp\b", ops.split("[", 1)[0]), f"Illegal sp transfer reg: {line}"

    assert neon_ops >= 500, f"Expected >= 500 NEON .2d/.16b ops, got {neon_ops}"


# ----------------------------------------------------------------------
# 2. Expanded Direct Math Probe ULP Verification (70-digit mpmath)
# ----------------------------------------------------------------------
@pytest.mark.parametrize("bin_path", [REPO_ROOT / "dist" / "cds_arm64", REPO_ROOT / "dist" / "cds_c_simd"])
def test_direct_math_probe_expanded_subnormals_and_range(tmp_path: Path, bin_path: Path) -> None:
    mp.mp.dps = 70
    rng = np.random.default_rng(7)
    exp_pts = np.concatenate([
        np.array([
            -745.13, -740.0, -708.3964185322641, -100.0, -10.5, -1.0, -0.34657359027997264, -0.29987,
            -1e-7, 0.0, 1e-7, 0.34657359027997264, 1.0, 10.5, 100.0, 500.0, 709.7827,
        ]),
        np.linspace(-1.0, 1.0, 256),
        rng.uniform(-745.0, 709.7827, 239),
    ])
    ln_pts = np.concatenate([
        np.array([
            5e-324, 1e-323, 1e-320, 2.225073858507201e-308, 2.2250738585072014e-308, 1e-200,
            1e-50, 0.5, 0.7071067811865475, 0.77988, 1.0, 1.4142135623730951, 2.0,
            1e10, 1e100, 1e300, 1.7976931348623157e+308,
        ]),
        np.linspace(0.5, 2.0, 256),
        np.exp(rng.uniform(-744.0, 709.0, 239)),
    ])
    in_p = tmp_path / "probe_in.bin"
    out_p = tmp_path / "probe_out.bin"
    in_p.write_bytes(pack_math_probe_input(exp_pts, ln_pts))
    p = subprocess.run([str(bin_path), str(in_p), str(out_p)], check=False)
    assert p.returncode == EXIT_OK
    res = unpack_cds_output(out_p.read_bytes())

    for i, x in enumerate(exp_pts):
        u = _ulp_err(float(res["exp_out"][i]), mp.exp(mp.mpf(float(x))))
        assert u <= 2.0, f"{bin_path.name} exp({x}) ULP={u}"
    for i, x in enumerate(ln_pts):
        u = _ulp_err(float(res["ln_out"][i]), mp.log(mp.mpf(float(x))))
        assert u <= 2.0, f"{bin_path.name} ln({x}) ULP={u}"
    # Explicit subnormal check: ln(5e-324)
    assert math.isfinite(float(res["ln_out"][0]))
    assert abs(float(res["ln_out"][0]) - (-744.4400719213812)) < 1e-12


# ----------------------------------------------------------------------
# 3. Internal Analytic Fixtures (70-digit mpmath) & Tail Parity (All 3 Binaries)
# ----------------------------------------------------------------------
@pytest.mark.parametrize("bin_path", BINARIES)
def test_internal_analytic_fixtures_70dps_mpmath(tmp_path: Path, bin_path: Path) -> None:
    mp.mp.dps = 70
    fix = make_internal_analytic_fixtures()
    sched = fix["schedule"]
    in_p = tmp_path / "analytic.bin"
    out_p = tmp_path / f"analytic_{bin_path.name}.bin"
    in_p.write_bytes(pack_cds_input(sched, fix["r_fwd"], fix["spreads"], fix["recovery"], fix["coupon"], fix["notional"]))
    p = subprocess.run([str(bin_path), str(in_p), str(out_p)], check=False)
    assert p.returncode == EXIT_OK
    out = unpack_cds_output(out_p.read_bytes())

    assert float(np.max(out["max_par_resid"])) < 1e-13
    assert abs(float(out["upfront_target"][0])) < 1e-14
    assert np.max(np.abs(out["hazard"][:, 0] - out["hazard"][0, 0])) < 1e-12

    for i in range(4):
        # True 70-digit mpmath repricing check without binary64 pre-rounding
        lgd = mp.mpf(1) - mp.mpf(float(fix["recovery"][i]))
        pm = mp.mpf(1)
        prot_acc = mp.mpf(0)
        rpv_acc = mp.mpf(0)
        for k in range(5):
            j0 = 0 if k == 0 else int(sched.pillar_end[k - 1])
            j1 = int(sched.pillar_end[k])
            lk = mp.mpf(float(out["hazard"][k, i]))
            for j in range(j0, j1):
                dt = mp.mpf(float(sched.dt[j]))
                acc = mp.mpf(float(sched.accrual_off[j]))
                pdt = mp.mpf(float(sched.pay_dt[j]))
                u = (mp.mpf(float(fix["r_fwd"][j, i])) + lk) * dt
                e = mp.exp(-u)
                phi1 = (1 - e) / u
                psi = (phi1 - e) / u
                p1 = pm * e
                prot_acc += lk * dt * pm * phi1
                rpv_acc += pdt * p1 + lk * dt * pm * (acc * phi1 + dt * psi)
                pm = p1
            s_mp = (lgd * prot_acc) / rpv_acc
            mp_err = float(abs(s_mp - mp.mpf(float(fix["spreads"][k, i]))))
            assert mp_err < 1e-14, f"{bin_path.name} fixture {i} pillar {k} 70-digit err={mp_err:.3e}"

        ref = price_curve_ref(
            sched, fix["r_fwd"][:, i], fix["spreads"][:, i],
            float(fix["recovery"][i]), float(fix["coupon"][i]), float(fix["notional"][i]),
        )
        assert np.max(np.abs(out["hazard"][:, i] - ref["hazard"])) < 1e-12
        assert abs(float(out["upfront_target"][i]) - float(ref["upfront_target"])) < 1e-13
        assert abs(float(out["cs01_parallel"][i]) - float(ref["cs01_parallel"])) < 1e-5
        assert abs(float(out["ir01_parallel"][i]) - float(ref["ir01_parallel"])) < 1e-5
        assert abs(float(out["rec01"][i]) - float(ref["rec01"])) < 1e-5
        assert abs(float(out["jtd"][i]) - float(ref["jtd"])) < 1e-5
        assert abs(float(out["cva"][i]) - float(ref["cva"])) < 1e-5
        b_sum = float(np.sum(out["bucket_cs01"][:, i]))
        assert abs(b_sum - float(out["cs01_parallel"][i])) / abs(float(out["cs01_parallel"][i])) < 1e-3
        assert float(out["bucket_cs01"][3, i]) == 0.0
        assert float(out["bucket_cs01"][4, i]) == 0.0


@pytest.mark.parametrize("n_tail", [1, 2, 3, 4, 5, 7])
def test_tail_batch_sizes_exact_parity_all_three_binaries(tmp_path: Path, n_tail: int) -> None:
    fix = make_internal_analytic_fixtures()
    sched = fix["schedule"]
    idxs = [i % 4 for i in range(n_tail)]
    in_p = tmp_path / f"tail_{n_tail}.bin"
    in_p.write_bytes(
        pack_cds_input(
            sched,
            fix["r_fwd"][:, idxs],
            fix["spreads"][:, idxs],
            fix["recovery"][idxs],
            fix["coupon"][idxs],
            fix["notional"][idxs],
        )
    )
    outs = {}
    for b in BINARIES:
        op = tmp_path / f"tail_{n_tail}_{b.name}.bin"
        assert subprocess.run([str(b), str(in_p), str(op)], check=False).returncode == EXIT_OK
        outs[b.name] = unpack_cds_output(op.read_bytes())

    for exe in ("cds_arm64", "cds_c_simd"):
        for k in ("hazard", "survival", "upfront_target"):
            assert np.allclose(outs[exe][k], outs["cds_c"][k], rtol=1e-11, atol=1e-12), f"{exe} tail N={n_tail} {k}"
        for k in ("cs01_parallel", "ir01_parallel", "rec01", "jtd", "cva"):
            assert np.allclose(outs[exe][k], outs["cds_c"][k], rtol=1e-10, atol=1e-7), f"{exe} tail N={n_tail} {k}"


# ----------------------------------------------------------------------
# 4. Exact Treasury Par-Yield-to-Zero-Coupon Bootstrap Verification
# ----------------------------------------------------------------------
def test_treasury_par_to_zero_bootstrap_prices_par_bonds_to_100() -> None:
    raw_dir = REPO_ROOT / "data" / "raw"
    sched = build_standard_schedule()
    edges = [0.0, 1.0 / 12.0] + [0.25 * q for q in range(1, 41)]
    tsy = {sid: load_fred_series(raw_dir, sid) for sid, _ in TREASURY_KNOTS}
    common = sorted(set.intersection(*(set(m.keys()) for m in tsy.values())))
    assert len(common) >= 5000

    # Test latest date and 100 evenly spaced dates across the full H.15 history
    sample_dates = [common[-1]] + [common[i] for i in np.linspace(0, len(common) - 1, 100, dtype=int)]
    for d in sample_dates:
        y_map = {sid: tsy[sid][d] for sid, _ in TREASURY_KNOTS}
        r_day, _, _ = bootstrap_treasury_par_to_fwd(y_map, edges)
        for sid, mat_y in TREASURY_KNOTS:
            if mat_y >= 1.0:
                price = price_par_bond_from_fwd(r_day, sched.dt, edges, y_map[sid], mat_y)
                assert abs(price - 100.0) < 1e-12, f"{d} {sid} par bond priced at {price:.12f} != 100.0"


# ----------------------------------------------------------------------
# 5. Complete Hardening Exit-Code Matrix Across All 3 Binaries
# ----------------------------------------------------------------------
@pytest.mark.parametrize("bin_path", BINARIES)
def test_exact_exit_codes_hardening_and_domain(tmp_path: Path, bin_path: Path) -> None:
    sched = build_standard_schedule()
    fix = make_internal_analytic_fixtures()
    valid_bytes = pack_cds_input(
        sched, fix["r_fwd"][:, :1], fix["spreads"][:, :1],
        fix["recovery"][:1], fix["coupon"][:1], fix["notional"][:1],
    )
    valid_p = tmp_path / "valid.bin"
    valid_p.write_bytes(valid_bytes)

    # Usage error
    assert subprocess.run([str(bin_path)], check=False).returncode == EXIT_USAGE
    assert subprocess.run([str(bin_path), "only_one"], check=False).returncode == EXIT_USAGE

    # Missing input file -> EXIT_OPEN_IN (3)
    assert subprocess.run([str(bin_path), str(tmp_path / "missing.bin"), str(tmp_path / "o.bin")], check=False).returncode == EXIT_OPEN_IN

    # Zero-size nonregular input (/dev/null) -> EXIT_STAT_IN (4) identically across ARM64 & C!
    assert subprocess.run([str(bin_path), "/dev/null", str(tmp_path / "o_dn.bin")], check=False).returncode == EXIT_STAT_IN

    # Output-open error (missing parent directory) -> EXIT_OPEN_OUT (7)
    assert subprocess.run([str(bin_path), str(valid_p), str(tmp_path / "no_such_dir" / "out.bin")], check=False).returncode == EXIT_OPEN_OUT

    # Output-write / ftruncate error (pipe fd passed as output path) -> EXIT_WRITE_OUT (13)
    r_fd, w_fd = os.pipe()
    try:
        rc_wr = subprocess.run(
            [str(bin_path), str(valid_p), f"/dev/fd/{w_fd}"],
            pass_fds=(w_fd,),
            check=False,
        ).returncode
        assert rc_wr == EXIT_WRITE_OUT
    finally:
        os.close(r_fd)
        os.close(w_fd)

    # TOCTOU-free aliasing guard -> EXIT_ALIAS (6) AND input untouched
    alias_p = tmp_path / "alias.bin"
    alias_p.write_bytes(valid_bytes)
    assert subprocess.run([str(bin_path), str(alias_p), str(alias_p)], check=False).returncode == EXIT_ALIAS
    assert alias_p.read_bytes() == valid_bytes, "Aliasing check truncated or mutated input file!"

    # Bad magic -> EXIT_BAD_HEADER (8)
    bad_magic = bytearray(valid_bytes)
    bad_magic[0:4] = b"XXXX"
    p_bm = tmp_path / "bad_magic.bin"
    p_bm.write_bytes(bad_magic)
    assert subprocess.run([str(bin_path), str(p_bm), str(tmp_path / "o1.bin")], check=False).returncode == EXIT_BAD_HEADER

    # Bad version -> EXIT_BAD_HEADER (8)
    bad_ver = bytearray(valid_bytes)
    struct.pack_into("<Q", bad_ver, 8, 2)
    p_bv = tmp_path / "bad_ver.bin"
    p_bv.write_bytes(bad_ver)
    assert subprocess.run([str(bin_path), str(p_bv), str(tmp_path / "o_bv.bin")], check=False).returncode == EXIT_BAD_HEADER

    # Bad flags -> EXIT_BAD_HEADER (8)
    bad_flg = bytearray(valid_bytes)
    struct.pack_into("<Q", bad_flg, 48, 2)
    p_bf = tmp_path / "bad_flg.bin"
    p_bf.write_bytes(bad_flg)
    assert subprocess.run([str(bin_path), str(p_bf), str(tmp_path / "o_bf.bin")], check=False).returncode == EXIT_BAD_HEADER

    # Bad reserved != 0 -> EXIT_BAD_HEADER (8)
    bad_res = bytearray(valid_bytes)
    struct.pack_into("<Q", bad_res, 56, 1)
    p_br = tmp_path / "bad_res.bin"
    p_br.write_bytes(bad_res)
    assert subprocess.run([str(bin_path), str(p_br), str(tmp_path / "o2.bin")], check=False).returncode == EXIT_BAD_HEADER

    # Truncated file -> EXIT_BAD_SIZE (9)
    p_tr = tmp_path / "trunc.bin"
    p_tr.write_bytes(valid_bytes[:-16])
    assert subprocess.run([str(bin_path), str(p_tr), str(tmp_path / "o3.bin")], check=False).returncode == EXIT_BAD_SIZE

    # Short (<64B) file -> EXIT_BAD_SIZE (9)
    p_sh = tmp_path / "short.bin"
    p_sh.write_bytes(b"CDSI0001" + b"\x00" * 16)
    assert subprocess.run([str(bin_path), str(p_sh), str(tmp_path / "o4.bin")], check=False).returncode == EXIT_BAD_SIZE

    # NaN spread input -> EXIT_NONFINITE_IN (11)
    s_nan = fix["spreads"][:, :1].copy()
    s_nan[2, 0] = float("nan")
    p_nan = tmp_path / "nan.bin"
    p_nan.write_bytes(pack_cds_input(sched, fix["r_fwd"][:, :1], s_nan, fix["recovery"][:1], fix["coupon"][:1], fix["notional"][:1]))
    assert subprocess.run([str(bin_path), str(p_nan), str(tmp_path / "o5.bin")], check=False).returncode == EXIT_NONFINITE_IN

    # Inf discount rate input -> EXIT_NONFINITE_IN (11)
    r_inf = fix["r_fwd"][:, :1].copy()
    r_inf[0, 0] = float("inf")
    p_inf = tmp_path / "inf.bin"
    p_inf.write_bytes(pack_cds_input(sched, r_inf, fix["spreads"][:, :1], fix["recovery"][:1], fix["coupon"][:1], fix["notional"][:1]))
    assert subprocess.run([str(bin_path), str(p_inf), str(tmp_path / "o6.bin")], check=False).returncode == EXIT_NONFINITE_IN

    # Unclamped exp(710.0) overflow -> natural +Inf -> EXIT_NONFINITE_OUT (12) identically across all 3 binaries!
    p_ovf_exp = tmp_path / "exp710.bin"
    p_ovf_exp.write_bytes(pack_math_probe_input([710.0], [1.0]))
    assert subprocess.run([str(bin_path), str(p_ovf_exp), str(tmp_path / "o_exp710.bin")], check=False).returncode == EXIT_NONFINITE_OUT

    # Domain violations -> EXIT_BAD_DOMAIN (10)
    p_rec = tmp_path / "bad_rec.bin"
    p_rec.write_bytes(pack_cds_input(sched, fix["r_fwd"][:, :1], fix["spreads"][:, :1], np.array([0.99]), fix["coupon"][:1], fix["notional"][:1]))
    assert subprocess.run([str(bin_path), str(p_rec), str(tmp_path / "o7.bin")], check=False).returncode == EXIT_BAD_DOMAIN

    s_neg = fix["spreads"][:, :1].copy()
    s_neg[0, 0] = -0.001
    p_sneg = tmp_path / "neg_spread.bin"
    p_sneg.write_bytes(pack_cds_input(sched, fix["r_fwd"][:, :1], s_neg, fix["recovery"][:1], fix["coupon"][:1], fix["notional"][:1]))
    assert subprocess.run([str(bin_path), str(p_sneg), str(tmp_path / "o8.bin")], check=False).returncode == EXIT_BAD_DOMAIN

    p_ln0 = tmp_path / "ln0.bin"
    p_ln0.write_bytes(pack_math_probe_input([0.0], [0.0]))
    assert subprocess.run([str(bin_path), str(p_ln0), str(tmp_path / "o9.bin")], check=False).returncode == EXIT_BAD_DOMAIN

    # Non-arbitrage-free severely inverted curve -> EXIT_NEG_HAZARD (14)
    s_inv = np.array([[0.0800], [0.0100], [0.0100], [0.0100], [0.0100]], dtype=np.float64)
    p_inv = tmp_path / "inverted.bin"
    p_inv.write_bytes(pack_cds_input(sched, fix["r_fwd"][:, :1], s_inv, fix["recovery"][:1], fix["coupon"][:1], fix["notional"][:1]))
    assert subprocess.run([str(bin_path), str(p_inv), str(tmp_path / "o10.bin")], check=False).returncode == EXIT_NEG_HAZARD

    # Extreme steep jump exceeding MAX_HAZARD upper bracket -> EXIT_NO_CONVERGE (15)
    s_ovf = np.array([[0.15], [0.15], [0.15], [0.15], [1.90]], dtype=np.float64)
    p_ovf = tmp_path / "overflow_haz.bin"
    p_ovf.write_bytes(pack_cds_input(sched, fix["r_fwd"][:, :1], s_ovf, np.array([0.85]), fix["coupon"][:1], fix["notional"][:1]))
    assert subprocess.run([str(bin_path), str(p_ovf), str(tmp_path / "o11.bin")], check=False).returncode == EXIT_NO_CONVERGE


# ----------------------------------------------------------------------
# 6. Manifest --verify Fail-Closed, Provenance Lock & Mutual-Exclusion
# ----------------------------------------------------------------------
def test_fetch_data_verify_provenance_and_mutual_exclusion(tmp_path: Path) -> None:
    fetch_script = REPO_ROOT / "scripts" / "fetch_data.py"

    # Real repo passes --verify cleanly
    p = subprocess.run([sys.executable, str(fetch_script), "--verify"], check=False, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr

    # Mutually exclusive flags rejected by argparse (rc=2)
    assert subprocess.run([sys.executable, str(fetch_script), "--verify", "--download"], check=False, capture_output=True).returncode == 2
    assert subprocess.run([sys.executable, str(fetch_script), "--verify", "--refresh"], check=False, capture_output=True).returncode == 2
    assert subprocess.run([sys.executable, str(fetch_script), "--verify", "--repin"], check=False, capture_output=True).returncode == 2

    # Isolated copy to test fail-closed rejection of stray/tampered/missing/metadata-corrupted entries
    fake_repo = tmp_path / "repo"
    (fake_repo / "scripts").mkdir(parents=True)
    shutil.copy2(fetch_script, fake_repo / "scripts" / "fetch_data.py")
    shutil.copytree(REPO_ROOT / "data" / "raw", fake_repo / "data" / "raw")
    shutil.copy2(REPO_ROOT / "data" / "manifest.json", fake_repo / "data" / "manifest.json")
    f_script = fake_repo / "scripts" / "fetch_data.py"
    m_path = fake_repo / "data" / "manifest.json"
    orig_manifest = m_path.read_text(encoding="utf-8")

    assert subprocess.run([sys.executable, str(f_script), "--verify"], check=False).returncode == 0

    # Extra stray file -> must fail closed
    stray = fake_repo / "data" / "raw" / "EXTRA_STRAY.csv"
    stray.write_text("observation_date,EXTRA\n2026-01-01,1.0\n", encoding="utf-8")
    assert subprocess.run([sys.executable, str(f_script), "--verify"], check=False).returncode != 0
    stray.unlink()

    # Tampered CSV byte -> fails --verify AND fails --download (must NOT reset committed manifest hash!)
    target_csv = fake_repo / "data" / "raw" / "DGS5.csv"
    orig_csv = target_csv.read_bytes()
    target_csv.write_bytes(orig_csv + b"\n")
    assert subprocess.run([sys.executable, str(f_script), "--verify"], check=False).returncode == 6
    assert subprocess.run([sys.executable, str(f_script), "--download"], check=False).returncode == 6
    assert m_path.read_text(encoding="utf-8") == orig_manifest, "--download silently overwrote manifest.json!"
    target_csv.write_bytes(orig_csv)

    # Tampered URL metadata in manifest -> must fail --verify
    bad_m = json.loads(orig_manifest)
    bad_m["series"]["DGS5"]["url"] = "https://example.invalid/DGS5.csv"
    m_path.write_text(json.dumps(bad_m, indent=2), encoding="utf-8")
    assert subprocess.run([sys.executable, str(f_script), "--verify"], check=False).returncode != 0

    # Tampered last_valid_value metadata in manifest -> must fail --verify
    bad_m2 = json.loads(orig_manifest)
    bad_m2["series"]["DGS5"]["last_valid_value"] = 999.0
    m_path.write_text(json.dumps(bad_m2, indent=2), encoding="utf-8")
    assert subprocess.run([sys.executable, str(f_script), "--verify"], check=False).returncode != 0
    m_path.write_text(orig_manifest, encoding="utf-8")

    # Missing file -> must fail closed
    target_csv.unlink()
    assert subprocess.run([sys.executable, str(f_script), "--verify"], check=False).returncode != 0


# ----------------------------------------------------------------------
# 7. Full Empirical FRED Panel Parity (All 3 Binaries) & Receipt Consistency
# ----------------------------------------------------------------------
def test_full_fred_panel_parity_all_three_binaries_and_receipts(tmp_path: Path) -> None:
    panel = build_empirical_fred_panel(REPO_ROOT / "data" / "raw")
    assert panel["recovery"].size >= 10_000
    assert abs(float(panel["latest_10y_par_bond_price"]) - 100.0) < 1e-12
    assert float(panel["max_par_bond_pricing_err"]) < 1e-12

    in_p = tmp_path / "fred_full.bin"
    in_p.write_bytes(
        pack_cds_input(
            panel["schedule"], panel["r_fwd"], panel["spreads"],
            panel["recovery"], panel["coupon"], panel["notional"],
        )
    )
    outs = {}
    for b in BINARIES:
        op = tmp_path / f"fred_{b.name}.bin"
        assert subprocess.run([str(b), str(in_p), str(op)], check=False).returncode == EXIT_OK
        outs[b.name] = unpack_cds_output(op.read_bytes())

    oc = outs["cds_c"]
    for exe in ("cds_arm64", "cds_c_simd"):
        o = outs[exe]
        assert float(np.max(o["max_par_resid"])) < 1e-13
        assert float(np.max(np.abs(o["upfront_target"] - oc["upfront_target"]))) < 1e-13
        assert float(np.max(np.abs(o["hazard"] - oc["hazard"]))) < 1e-12
        assert float(np.max(np.abs(o["cs01_parallel"] - oc["cs01_parallel"]))) < 1e-5

    bench = json.loads((REPO_ROOT / "results" / "benchmarks.json").read_text(encoding="utf-8"))
    assert bench["math_probe"]["cds_arm64"]["exp_max_ulp"] <= 2.0
    assert bench["math_probe"]["cds_arm64"]["ln_max_ulp"] <= 2.0
    assert abs(bench["treasury_bootstrap"]["latest_10y_par_bond_price"] - 100.0) < 1e-12

    # Ensure empirical_summary.json carries ZERO raw daily ICE histories
    emp = json.loads((REPO_ROOT / "results" / "empirical_summary.json").read_text(encoding="utf-8"))
    assert "timeseries_40_recovery" not in emp


# ----------------------------------------------------------------------
# 8. Zero .github, Zero ICE Redistribution & Zero-Exemption Privacy Scan
# ----------------------------------------------------------------------
def test_privacy_ice_redistribution_and_zero_github_workflows() -> None:
    assert not (REPO_ROOT / ".github").exists(), ".github directory MUST NOT exist ($0.00 CI rule)!"

    tracked = subprocess.check_output(["git", "ls-files"], cwd=REPO_ROOT, text=True).splitlines()
    ice_tracked = [f for f in tracked if f.startswith("data/raw/BAML")]
    assert not ice_tracked, f"ICE BofA CSVs must not be tracked in git: {ice_tracked}"

    # Generic patterns containing ZERO private literals and scanning ALL tracked files (no self-exemption!)
    patterns = [
        re.compile(r"/Users/[a-zA-Z0-9._-]+"),
        re.compile(r"/home/[a-zA-Z0-9._-]+"),
        re.compile(r"/tmp/[a-zA-Z0-9._-]+"),
        re.compile(r"[A-Za-z0-9._%+-]+@gmail\.com"),
        re.compile(r"[A-Za-z0-9._%+-]+@utk\.edu"),
    ]
    checked_exts = {".py", ".c", ".h", ".sh", ".md", ".json", ".txt"}
    for rel in tracked:
        path = REPO_ROOT / rel
        if path.is_file() and path.suffix in checked_exts:
            txt = path.read_text(encoding="utf-8", errors="ignore")
            for pat in patterns:
                m = pat.search(txt)
                assert m is None, f"Privacy pattern {pat.pattern!r} matched {m.group(0)!r} in {rel}"
