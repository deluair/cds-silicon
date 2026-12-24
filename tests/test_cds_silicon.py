"""Comprehensive verification & hardening test suite for cds-silicon.

Covers:
1. Standalone ARM64 Mach-O binary integrity (<= 65,536 B, zero dylibs, empty nm -u,
   valid codesign, zero x18/udf in disassembly, NEON instruction presence).
2. Direct math probe ULP verification of _exp_4d / _ln_2d against 50-digit mpmath
   including IEEE-754 subnormals (5e-324) and [-745.13, +709.7827].
3. Official ISDA Standard Model validation fixtures vs 50-digit mpmath & Python ref,
   plus tail batch sizes (N = 1, 2, 3, 4, 5, 7) and bucketed CS01 additivity.
4. Exact exit codes across all 3 binaries (cds_arm64, cds_c, cds_c_simd) on every
   malformed, domain, NaN/Inf, aliasing, negative-hazard, and overflow case.
5. Read-only fail-closed manifest verification (missing/extra/tampered files & CLI mutual exclusion).
6. Full empirical FRED panel (15,687 curves) parity & machine-precision residual check.
7. Privacy & budget hygiene (zero .github directory, zero private paths/emails/hostnames).
"""

from __future__ import annotations

import json
import math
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
    EXIT_OK,
    EXIT_OPEN_IN,
    EXIT_USAGE,
    build_empirical_fred_panel,
    build_standard_schedule,
    make_isda_validation_fixtures,
    pack_cds_input,
    pack_math_probe_input,
    price_curve_ref,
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
# 1. ARM64 Mach-O & Clean Disassembly Hardening (Rules #5 & #6)
# ----------------------------------------------------------------------
def test_arm64_binary_size_and_zero_imports() -> None:
    assert ARM64_BIN.is_file()
    sz = ARM64_BIN.stat().st_size
    assert 4096 <= sz <= 65536, f"Binary size {sz} outside [4096, 65536]"

    ot = subprocess.run(["otool", "-L", str(ARM64_BIN)], capture_output=True, text=True, check=True)
    lines = [ln.strip() for ln in ot.stdout.splitlines() if ln.strip()]
    assert len(lines) == 1 and lines[0].endswith("cds_arm64:"), f"Unexpected dylibs: {lines}"

    nm = subprocess.run(["nm", "-u", str(ARM64_BIN)], capture_output=True, text=True)
    assert nm.returncode == 0
    assert nm.stdout.strip() == "" and nm.stderr.strip() == ""

    cs = subprocess.run(["codesign", "-vvv", str(ARM64_BIN)], capture_output=True, text=True)
    assert cs.returncode == 0, cs.stderr


def test_arm64_clean_disassembly_and_neon_density() -> None:
    dis = subprocess.check_output(["objdump", "-d", str(ARM64_BIN)], text=True)
    assert not re.search(r"\b[xw]18\b", dis), "Forbidden Darwin register x18/w18 found in disassembly!"
    assert not re.search(r"\budf\b", dis), "Undefined instruction udf found in disassembly!"
    neon_ops = re.findall(r"\.(2d|16b)\b", dis)
    assert len(neon_ops) >= 500, f"Expected >= 500 NEON .2d/.16b ops, got {len(neon_ops)}"


# ----------------------------------------------------------------------
# 2. Direct Math Probe ULP Verification (Rule #4)
# ----------------------------------------------------------------------
@pytest.mark.parametrize("bin_path", [REPO_ROOT / "dist" / "cds_arm64", REPO_ROOT / "dist" / "cds_c_simd"])
def test_direct_math_probe_subnormals_and_range(tmp_path: Path, bin_path: Path) -> None:
    mp.mp.dps = 50
    exp_pts = [
        -745.13, -740.0, -708.3964185322641, -100.0, -10.5, -1.0, -0.34657359027997264, -1e-7,
        0.0, 1e-7, 0.34657359027997264, 1.0, 10.5, 100.0, 500.0, 709.7827,
    ]
    ln_pts = [
        5e-324, 1e-323, 1e-320, 2.225073858507201e-308, 2.2250738585072014e-308, 1e-200,
        1e-50, 0.5, 0.7071067811865475, 1.0, 1.4142135623730951, 2.0, 1e10, 1e100, 1e300, 1.7976931348623157e+308,
    ]
    in_p = tmp_path / "probe_in.bin"
    out_p = tmp_path / "probe_out.bin"
    in_p.write_bytes(pack_math_probe_input(exp_pts, ln_pts))
    p = subprocess.run([str(bin_path), str(in_p), str(out_p)])
    assert p.returncode == EXIT_OK
    res = unpack_cds_output(out_p.read_bytes())

    for i, x in enumerate(exp_pts):
        u = _ulp_err(float(res["exp_out"][i]), mp.exp(mp.mpf(x)))
        assert u <= 2.0, f"{bin_path.name} exp({x}) ULP={u}"
    for i, x in enumerate(ln_pts):
        u = _ulp_err(float(res["ln_out"][i]), mp.log(mp.mpf(x)))
        assert u <= 2.0, f"{bin_path.name} ln({x}) ULP={u}"
    # Explicit subnormal check: ln(5e-324)
    assert math.isfinite(float(res["ln_out"][0]))
    assert abs(float(res["ln_out"][0]) - (-744.4400719213812)) < 1e-12


# ----------------------------------------------------------------------
# 3. ISDA Validation Fixtures, Tail Sizes & Bucketed CS01 Additivity
# ----------------------------------------------------------------------
@pytest.mark.parametrize("bin_path", BINARIES)
def test_isda_validation_fixtures_all_binaries(tmp_path: Path, bin_path: Path) -> None:
    fix = make_isda_validation_fixtures()
    sched = fix["schedule"]
    in_p = tmp_path / "isda.bin"
    out_p = tmp_path / f"isda_{bin_path.name}.bin"
    in_p.write_bytes(pack_cds_input(sched, fix["r_fwd"], fix["spreads"], fix["recovery"], fix["coupon"], fix["notional"]))
    p = subprocess.run([str(bin_path), str(in_p), str(out_p)])
    assert p.returncode == EXIT_OK
    out = unpack_cds_output(out_p.read_bytes())

    assert float(np.max(out["max_par_resid"])) < 1e-13
    # Flat 100bp spread with 100bp coupon -> exact zero upfront
    assert abs(float(out["upfront_target"][0])) < 1e-14
    # Flat 100bp curve -> constant hazard across all 5 pillars
    assert np.max(np.abs(out["hazard"][:, 0] - out["hazard"][0, 0])) < 1e-12

    for i in range(4):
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
        # Bucketed CS01 sum approximately equals parallel CS01 (exact up to O(bp^2) cross-gamma!)
        b_sum = float(np.sum(out["bucket_cs01"][:, i]))
        assert abs(b_sum - float(out["cs01_parallel"][i])) / abs(float(out["cs01_parallel"][i])) < 1e-3
        # Pillars beyond target (7Y, 10Y for 5Y target) have zero bucket CS01
        assert float(out["bucket_cs01"][3, i]) == 0.0
        assert float(out["bucket_cs01"][4, i]) == 0.0


@pytest.mark.parametrize("n_tail", [1, 2, 3, 4, 5, 7])
def test_tail_batch_sizes_exact_parity(tmp_path: Path, n_tail: int) -> None:
    fix = make_isda_validation_fixtures()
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
        assert subprocess.run([str(b), str(in_p), str(op)]).returncode == EXIT_OK
        outs[b.name] = unpack_cds_output(op.read_bytes())
    for k in ("hazard", "survival", "upfront_target"):
        assert np.allclose(outs["cds_arm64"][k], outs["cds_c"][k], rtol=1e-11, atol=1e-12), f"Tail N={n_tail} mismatch on {k}"
    for k in ("cs01_parallel", "ir01_parallel", "rec01", "jtd", "cva"):
        assert np.allclose(outs["cds_arm64"][k], outs["cds_c"][k], rtol=1e-10, atol=1e-7), f"Tail N={n_tail} mismatch on {k}"


# ----------------------------------------------------------------------
# 4. Exact Non-Zero Exit Codes on Hardening / Domain / Arbitrage Errors (Rules #1, #2, #3, #7)
# ----------------------------------------------------------------------
@pytest.mark.parametrize("bin_path", BINARIES)
def test_exact_exit_codes_hardening_and_domain(tmp_path: Path, bin_path: Path) -> None:
    sched = build_standard_schedule()
    fix = make_isda_validation_fixtures()
    valid_bytes = pack_cds_input(sched, fix["r_fwd"][:, :1], fix["spreads"][:, :1], fix["recovery"][:1], fix["coupon"][:1], fix["notional"][:1])

    # Usage error
    assert subprocess.run([str(bin_path)]).returncode == EXIT_USAGE
    assert subprocess.run([str(bin_path), "only_one"]).returncode == EXIT_USAGE

    # Missing input file
    assert subprocess.run([str(bin_path), str(tmp_path / "missing.bin"), str(tmp_path / "o.bin")]).returncode == EXIT_OPEN_IN

    # Rule #1: TOCTOU-free aliasing guard — output == input MUST exit EXIT_ALIAS AND leave input bytes intact!
    alias_p = tmp_path / "alias.bin"
    alias_p.write_bytes(valid_bytes)
    assert subprocess.run([str(bin_path), str(alias_p), str(alias_p)]).returncode == EXIT_ALIAS
    assert alias_p.read_bytes() == valid_bytes, "Aliasing check truncated or mutated input file!"

    # Bad magic -> EXIT_BAD_HEADER
    bad_magic = bytearray(valid_bytes)
    bad_magic[0:4] = b"XXXX"
    p_bm = tmp_path / "bad_magic.bin"
    p_bm.write_bytes(bad_magic)
    assert subprocess.run([str(bin_path), str(p_bm), str(tmp_path / "o1.bin")]).returncode == EXIT_BAD_HEADER

    # Bad reserved != 0 -> EXIT_BAD_HEADER
    bad_res = bytearray(valid_bytes)
    struct.pack_into("<Q", bad_res, 56, 1)
    p_br = tmp_path / "bad_res.bin"
    p_br.write_bytes(bad_res)
    assert subprocess.run([str(bin_path), str(p_br), str(tmp_path / "o2.bin")]).returncode == EXIT_BAD_HEADER

    # Truncated file -> EXIT_BAD_SIZE
    p_tr = tmp_path / "trunc.bin"
    p_tr.write_bytes(valid_bytes[:-16])
    assert subprocess.run([str(bin_path), str(p_tr), str(tmp_path / "o3.bin")]).returncode == EXIT_BAD_SIZE

    # Short (<64B) file -> EXIT_BAD_SIZE
    p_sh = tmp_path / "short.bin"
    p_sh.write_bytes(b"CDSI0001" + b"\x00" * 16)
    assert subprocess.run([str(bin_path), str(p_sh), str(tmp_path / "o4.bin")]).returncode == EXIT_BAD_SIZE

    # NaN spread input -> EXIT_NONFINITE_IN
    s_nan = fix["spreads"][:, :1].copy()
    s_nan[2, 0] = float("nan")
    p_nan = tmp_path / "nan.bin"
    p_nan.write_bytes(pack_cds_input(sched, fix["r_fwd"][:, :1], s_nan, fix["recovery"][:1], fix["coupon"][:1], fix["notional"][:1]))
    assert subprocess.run([str(bin_path), str(p_nan), str(tmp_path / "o5.bin")]).returncode == EXIT_NONFINITE_IN

    # Inf discount rate input -> EXIT_NONFINITE_IN
    r_inf = fix["r_fwd"][:, :1].copy()
    r_inf[0, 0] = float("inf")
    p_inf = tmp_path / "inf.bin"
    p_inf.write_bytes(pack_cds_input(sched, r_inf, fix["spreads"][:, :1], fix["recovery"][:1], fix["coupon"][:1], fix["notional"][:1]))
    assert subprocess.run([str(bin_path), str(p_inf), str(tmp_path / "o6.bin")]).returncode == EXIT_NONFINITE_IN

    # Domain violation: recovery = 0.99 (> MAX_RECOVERY = 0.95) -> EXIT_BAD_DOMAIN
    p_rec = tmp_path / "bad_rec.bin"
    p_rec.write_bytes(pack_cds_input(sched, fix["r_fwd"][:, :1], fix["spreads"][:, :1], np.array([0.99]), fix["coupon"][:1], fix["notional"][:1]))
    assert subprocess.run([str(bin_path), str(p_rec), str(tmp_path / "o7.bin")]).returncode == EXIT_BAD_DOMAIN

    # Domain violation: negative spread -> EXIT_BAD_DOMAIN
    s_neg = fix["spreads"][:, :1].copy()
    s_neg[0, 0] = -0.001
    p_sneg = tmp_path / "neg_spread.bin"
    p_sneg.write_bytes(pack_cds_input(sched, fix["r_fwd"][:, :1], s_neg, fix["recovery"][:1], fix["coupon"][:1], fix["notional"][:1]))
    assert subprocess.run([str(bin_path), str(p_sneg), str(tmp_path / "o8.bin")]).returncode == EXIT_BAD_DOMAIN

    # Domain violation: math probe ln(0.0) -> EXIT_BAD_DOMAIN
    p_ln0 = tmp_path / "ln0.bin"
    p_ln0.write_bytes(pack_math_probe_input([0.0], [0.0]))
    assert subprocess.run([str(bin_path), str(p_ln0), str(tmp_path / "o9.bin")]).returncode == EXIT_BAD_DOMAIN

    # Non-arbitrage-free severely inverted curve -> EXIT_NEG_HAZARD (14)!
    s_inv = np.array([[0.0800], [0.0100], [0.0100], [0.0100], [0.0100]], dtype=np.float64)
    p_inv = tmp_path / "inverted.bin"
    p_inv.write_bytes(pack_cds_input(sched, fix["r_fwd"][:, :1], s_inv, fix["recovery"][:1], fix["coupon"][:1], fix["notional"][:1]))
    assert subprocess.run([str(bin_path), str(p_inv), str(tmp_path / "o10.bin")]).returncode == EXIT_NEG_HAZARD

    # Extreme steep jump exceeding MAX_HAZARD upper bracket -> EXIT_NO_CONVERGE (15)!
    s_ovf = np.array([[0.15], [0.15], [0.15], [0.15], [1.90]], dtype=np.float64)
    p_ovf = tmp_path / "overflow_haz.bin"
    p_ovf.write_bytes(pack_cds_input(sched, fix["r_fwd"][:, :1], s_ovf, np.array([0.85]), fix["coupon"][:1], fix["notional"][:1]))
    assert subprocess.run([str(bin_path), str(p_ovf), str(tmp_path / "o11.bin")]).returncode == EXIT_NO_CONVERGE


# ----------------------------------------------------------------------
# 5. Manifest --verify Fail-Closed & Mutual-Exclusion Tests (Rule #6)
# ----------------------------------------------------------------------
def test_fetch_data_verify_and_mutual_exclusion(tmp_path: Path) -> None:
    fetch_script = REPO_ROOT / "scripts" / "fetch_data.py"

    # Real repo passes --verify cleanly
    p = subprocess.run([sys.executable, str(fetch_script), "--verify"], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr

    # Mutually exclusive flags rejected by argparse (rc=2)
    p_mx = subprocess.run([sys.executable, str(fetch_script), "--verify", "--download"], capture_output=True, text=True)
    assert p_mx.returncode == 2
    p_mx2 = subprocess.run([sys.executable, str(fetch_script), "--verify", "--refresh"], capture_output=True, text=True)
    assert p_mx2.returncode == 2

    # Clone data + script into isolated temp dir to test fail-closed rejection of extra/missing/tampered files
    fake_repo = tmp_path / "repo"
    (fake_repo / "scripts").mkdir(parents=True)
    shutil.copy2(fetch_script, fake_repo / "scripts" / "fetch_data.py")
    shutil.copytree(REPO_ROOT / "data" / "raw", fake_repo / "data" / "raw")
    shutil.copy2(REPO_ROOT / "data" / "manifest.json", fake_repo / "data" / "manifest.json")
    f_script = fake_repo / "scripts" / "fetch_data.py"

    assert subprocess.run([sys.executable, str(f_script), "--verify"]).returncode == 0

    # Extra stray file -> must fail closed!
    stray = fake_repo / "data" / "raw" / "EXTRA_STRAY.csv"
    stray.write_text("observation_date,EXTRA\n2026-01-01,1.0\n", encoding="utf-8")
    assert subprocess.run([sys.executable, str(f_script), "--verify"]).returncode != 0
    stray.unlink()

    # Tampered CSV byte -> must fail closed!
    target_csv = fake_repo / "data" / "raw" / "DGS5.csv"
    orig = target_csv.read_bytes()
    target_csv.write_bytes(orig + b"\n")
    assert subprocess.run([sys.executable, str(f_script), "--verify"]).returncode != 0
    target_csv.write_bytes(orig)

    # Missing file -> must fail closed!
    target_csv.unlink()
    assert subprocess.run([sys.executable, str(f_script), "--verify"]).returncode != 0


# ----------------------------------------------------------------------
# 6. Full Empirical FRED Panel Parity & Receipt Consistency
# ----------------------------------------------------------------------
def test_full_fred_panel_parity_and_receipts(tmp_path: Path) -> None:
    panel = build_empirical_fred_panel(REPO_ROOT / "data" / "raw")
    assert panel["recovery"].size >= 10_000
    in_p = tmp_path / "fred_full.bin"
    in_p.write_bytes(
        pack_cds_input(
            panel["schedule"], panel["r_fwd"], panel["spreads"],
            panel["recovery"], panel["coupon"], panel["notional"],
        )
    )
    out_c = tmp_path / "fred_c.bin"
    out_a = tmp_path / "fred_a.bin"
    assert subprocess.run([str(REPO_ROOT / "dist" / "cds_c"), str(in_p), str(out_c)]).returncode == EXIT_OK
    assert subprocess.run([str(ARM64_BIN), str(in_p), str(out_a)]).returncode == EXIT_OK
    oc = unpack_cds_output(out_c.read_bytes())
    oa = unpack_cds_output(out_a.read_bytes())

    assert float(np.max(oa["max_par_resid"])) < 1e-13
    assert float(np.max(np.abs(oa["upfront_target"] - oc["upfront_target"]))) < 1e-13
    assert float(np.max(np.abs(oa["hazard"] - oc["hazard"]))) < 1e-12
    assert float(np.max(np.abs(oa["cs01_parallel"] - oc["cs01_parallel"]))) < 1e-5

    # Verify results JSON receipts exist and match real data
    bench = json.loads((REPO_ROOT / "results" / "benchmarks.json").read_text(encoding="utf-8"))
    assert bench["full_grouped"]["speedup_arm64_vs_c_simd"] > 1.0
    assert bench["full_grouped"]["speedup_arm64_vs_c"] > 1.5
    assert bench["math_probe"]["cds_arm64"]["exp_max_ulp"] <= 2.0
    assert bench["math_probe"]["cds_arm64"]["ln_max_ulp"] <= 2.0


# ----------------------------------------------------------------------
# 7. Zero .github Directory & Zero Private Literals Hygiene
# ----------------------------------------------------------------------
def test_privacy_and_zero_github_workflows() -> None:
    assert not (REPO_ROOT / ".github").exists(), ".github directory MUST NOT exist ($0.00 CI rule)!"
    forbidden = [
        "/" + "Users/",
        "/" + "tmp/",
        "dulal" + "m5",
        "agent" + "box",
        "dot" + "files",
        "gmail" + ".com",
    ]
    checked_exts = {".py", ".c", ".h", ".sh", ".md", ".json"}
    for path in REPO_ROOT.rglob("*"):
        if ".git" in path.parts or ("data" in path.parts and "work" in path.parts):
            continue
        if path.is_file() and path.suffix in checked_exts:
            txt = path.read_text(encoding="utf-8", errors="ignore")
            for tok in forbidden:
                assert tok not in txt, f"Forbidden private literal found in {path.relative_to(REPO_ROOT)}"
