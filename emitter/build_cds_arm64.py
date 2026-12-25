#!/usr/bin/env python3
"""Raw Apple Silicon ARM64+NEON Mach-O emitter for dist/cds_arm64.

Emits a standalone ad-hoc codesigned ARM64 Mach-O executable (<= 65,536 bytes,
zero libc/libm imports, empty `otool -L`, empty `nm -u`) implementing:
- 4-curve dual-bank NEON (.2d x 2) ISDA Standard Model hazard-curve bootstrap
  with exact continuous-time piecewise-constant protection leg, fee leg, and
  analytic accrual-on-default (AoD) + exact analytic derivatives.
- Zero-spill hot interval integration loop, dual-wide LDP/STP SoA memory
  streaming, branchless Estrin Taylor fast path (|u| < 0.05) + split-k
  _exp_2d and branchless 2^54 subnormal-safe _ln_2d.
- Direct math probe mode (flags == 1), TOCTOU-free aliasing guard, private
  MAP_PRIVATE|MAP_ANON input copy, pre/post IEEE-754 finiteness guards, and
  strict no-arbitrage negative-hazard rejection.
"""

from __future__ import annotations

import struct
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_BIN = REPO_ROOT / "dist" / "cds_arm64"

# Darwin ARM64 syscall numbers
SYS_EXIT = 1
SYS_READ = 3
SYS_WRITE = 4
SYS_OPEN = 5
SYS_CLOSE = 6
SYS_MUNMAP = 73
SYS_MMAP = 197
SYS_FTRUNCATE = 201
SYS_FSTAT64 = 339

O_RDONLY = 0x0
O_WRONLY_CREAT = 0x201  # O_WRONLY | O_CREAT (NO O_TRUNC!)
PROT_RW = 0x3
MAP_PRIV_ANON = 0x1002
EINTR = 4

# Exact shared ABI & exit codes
CDS_INPUT_MAGIC = 0x3130303049534443
CDS_OUTPUT_MAGIC = 0x313030304F534443
CDS_ABI_VERSION = 1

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

MAX_CURVES = 1_000_000
MAX_INTERVALS = 64
MAX_PILLARS = 8

# Register aliases (NEVER use x18 — Darwin platform reserved!)
XZR = 31
SP = 31
FP = 29
LR = 30


def _chk_gpr(r: int, allow_sp_or_zr: bool = False) -> int:
    if r == 18:
        raise ValueError("Forbidden Darwin platform register x18!")
    if allow_sp_or_zr:
        if not (0 <= r <= 31):
            raise ValueError(f"Bad GPR {r}")
    else:
        if not (0 <= r <= 30):
            raise ValueError(f"Bad GPR {r} (reg 31 not allowed here)")
    return r


def _chk_v(v: int) -> int:
    if not (0 <= v <= 31):
        raise ValueError(f"Bad NEON reg v{v}")
    return v


class Arm64Asm:
    """Minimal, strict ARM64 + NEON instruction assembler with label fixups."""

    def __init__(self) -> None:
        self.insns: list[int] = []
        self.labels: dict[str, int] = {}
        self.fixups: list[tuple[int, str, str]] = []
        self.consts: list[tuple[int, int]] = []  # 16-byte .2d pairs (lo64, hi64)
        self.const_map: dict[tuple[int, int], int] = {}
        self.const_labels: dict[str, int] = {}

    def pc(self) -> int:
        return len(self.insns) * 4

    def emit(self, word: int) -> None:
        if word == 0 or (word & 0xFFFF0000) == 0:
            raise ValueError(f"Refusing to emit UDF/zero word: 0x{word:08x}")
        self.insns.append(word & 0xFFFFFFFF)

    def label(self, name: str) -> None:
        if name in self.labels:
            raise ValueError(f"Duplicate label {name}")
        self.labels[name] = self.pc()

    def add_const_f64(self, name: str, val: float) -> int:
        bits = struct.unpack("<Q", struct.pack("<d", val))[0]
        return self.add_const_u64(name, bits)

    def add_const_u64(self, name: str, bits: int) -> int:
        key = (bits & 0xFFFFFFFFFFFFFFFF, bits & 0xFFFFFFFFFFFFFFFF)
        if key in self.const_map:
            off = self.const_map[key]
        else:
            off = len(self.consts) * 16
            self.consts.append(key)
            self.const_map[key] = off
        self.const_labels[name] = off
        return off

    def coff(self, name: str) -> int:
        return self.const_labels[name]

    # --- Data processing (GPR) ---
    def movz(self, rd: int, imm16: int, shift: int = 0) -> None:
        _chk_gpr(rd)
        assert shift in (0, 16, 32, 48)
        hw = shift // 16
        self.emit(0xD2800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | rd)

    def movk(self, rd: int, imm16: int, shift: int = 0) -> None:
        _chk_gpr(rd)
        assert shift in (0, 16, 32, 48)
        hw = shift // 16
        self.emit(0xF2800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | rd)

    def movn(self, rd: int, imm16: int, shift: int = 0) -> None:
        _chk_gpr(rd)
        assert shift in (0, 16, 32, 48)
        hw = shift // 16
        self.emit(0x92800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | rd)

    def mov_imm64(self, rd: int, val: int) -> None:
        _chk_gpr(rd)
        v = val & 0xFFFFFFFFFFFFFFFF
        if v == 0:
            self.movz(rd, 0, 0)
            return
        if (~v & 0xFFFFFFFFFFFFFFFF) <= 0xFFFF:
            self.movn(rd, (~v) & 0xFFFF, 0)
            return
        first = True
        for sh in (0, 16, 32, 48):
            chunk = (v >> sh) & 0xFFFF
            if chunk != 0:
                if first:
                    self.movz(rd, chunk, sh)
                    first = False
                else:
                    self.movk(rd, chunk, sh)
        if first:
            self.movz(rd, 0, 0)

    def mov_reg(self, rd: int, rm: int) -> None:
        _chk_gpr(rd)
        _chk_gpr(rm, allow_sp_or_zr=True)
        # ORR Xd, XZR, Xm
        self.emit(0xAA0003E0 | (rm << 16) | rd)

    def mov_from_sp(self, rd: int) -> None:
        _chk_gpr(rd)
        self.add_imm(rd, SP, 0)

    def add_imm(self, rd: int, rn: int, imm12: int, shift12: bool = False) -> None:
        _chk_gpr(rd, allow_sp_or_zr=True)
        _chk_gpr(rn, allow_sp_or_zr=True)
        assert 0 <= imm12 <= 0xFFF
        sh = 1 if shift12 else 0
        self.emit(0x91000000 | (sh << 22) | (imm12 << 10) | (rn << 5) | rd)

    def sub_imm(self, rd: int, rn: int, imm12: int, shift12: bool = False) -> None:
        _chk_gpr(rd, allow_sp_or_zr=True)
        _chk_gpr(rn, allow_sp_or_zr=True)
        assert 0 <= imm12 <= 0xFFF
        sh = 1 if shift12 else 0
        self.emit(0xD1000000 | (sh << 22) | (imm12 << 10) | (rn << 5) | rd)

    def add_sp_big(self, rd: int, rn: int, offset: int) -> None:
        assert offset >= 0
        lo = offset & 0xFFF
        hi = (offset >> 12) & 0xFFF
        assert (offset >> 24) == 0
        if hi and lo:
            self.add_imm(rd, rn, hi, shift12=True)
            self.add_imm(rd, rd, lo, shift12=False)
        elif hi:
            self.add_imm(rd, rn, hi, shift12=True)
        else:
            self.add_imm(rd, rn, lo, shift12=False)

    def sub_sp_big(self, rd: int, rn: int, offset: int) -> None:
        assert offset >= 0
        lo = offset & 0xFFF
        hi = (offset >> 12) & 0xFFF
        assert (offset >> 24) == 0
        if hi and lo:
            self.sub_imm(rd, rn, hi, shift12=True)
            self.sub_imm(rd, rd, lo, shift12=False)
        elif hi:
            self.sub_imm(rd, rn, hi, shift12=True)
        else:
            self.sub_imm(rd, rn, lo, shift12=False)

    def add_reg(self, rd: int, rn: int, rm: int, lsl: int = 0) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        _chk_gpr(rm)
        assert 0 <= lsl <= 63
        self.emit(0x8B000000 | (rm << 16) | (lsl << 10) | (rn << 5) | rd)

    def sub_reg(self, rd: int, rn: int, rm: int, lsl: int = 0) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        _chk_gpr(rm)
        assert 0 <= lsl <= 63
        self.emit(0xCB000000 | (rm << 16) | (lsl << 10) | (rn << 5) | rd)

    def mul(self, rd: int, rn: int, rm: int) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        _chk_gpr(rm)
        self.emit(0x9B007C00 | (rm << 16) | (rn << 5) | rd)

    def madd(self, rd: int, rn: int, rm: int, ra: int) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        _chk_gpr(rm)
        _chk_gpr(ra)
        self.emit(0x9B000000 | (rm << 16) | (ra << 10) | (rn << 5) | rd)

    def lsl_imm(self, rd: int, rn: int, sh: int) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        assert 1 <= sh <= 63
        immr = (-sh) & 63
        imms = 63 - sh
        self.emit(0xD3400000 | (1 << 22) | (immr << 16) | (imms << 10) | (rn << 5) | rd)

    def lsr_imm(self, rd: int, rn: int, sh: int) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        assert 1 <= sh <= 63
        self.emit(0xD340FC00 | (1 << 22) | (sh << 16) | (rn << 5) | rd)

    def and_reg(self, rd: int, rn: int, rm: int) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        _chk_gpr(rm)
        self.emit(0x8A000000 | (rm << 16) | (rn << 5) | rd)

    def orr_reg(self, rd: int, rn: int, rm: int) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        _chk_gpr(rm)
        self.emit(0xAA000000 | (rm << 16) | (rn << 5) | rd)

    def cmp_imm(self, rn: int, imm12: int) -> None:
        _chk_gpr(rn)
        assert 0 <= imm12 <= 0xFFF
        self.emit(0xF100001F | (imm12 << 10) | (rn << 5))

    def cmp_reg(self, rn: int, rm: int) -> None:
        _chk_gpr(rn)
        _chk_gpr(rm)
        self.emit(0xEB00001F | (rm << 16) | (rn << 5))

    def tst_reg(self, rn: int, rm: int) -> None:
        _chk_gpr(rn)
        _chk_gpr(rm)
        self.emit(0xEA00001F | (rm << 16) | (rn << 5))

    def csel(self, rd: int, rn: int, rm: int, cond: str) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        _chk_gpr(rm)
        self.emit(0x9A800000 | (rm << 16) | (_COND[cond] << 12) | (rn << 5) | rd)

    # --- Loads & Stores (GPR) ---
    def ldr_x_post(self, rt: int, rn: int, imm9: int) -> None:
        _chk_gpr(rt)
        _chk_gpr(rn, allow_sp_or_zr=True)
        assert -256 <= imm9 <= 255
        self.emit(0xF8400400 | ((imm9 & 0x1FF) << 12) | (rn << 5) | rt)

    def subs_imm(self, rd: int, rn: int, imm12: int) -> None:
        _chk_gpr(rd, allow_sp_or_zr=True)
        _chk_gpr(rn, allow_sp_or_zr=True)
        assert 0 <= imm12 <= 0xFFF
        self.emit(0xF1000000 | (imm12 << 10) | (rn << 5) | rd)

    def ldr_x(self, rt: int, rn: int, imm_bytes: int = 0) -> None:
        _chk_gpr(rt)
        _chk_gpr(rn, allow_sp_or_zr=True)
        assert imm_bytes >= 0 and imm_bytes % 8 == 0 and (imm_bytes // 8) <= 0xFFF
        self.emit(0xF9400000 | ((imm_bytes // 8) << 10) | (rn << 5) | rt)

    def str_x(self, rt: int, rn: int, imm_bytes: int = 0) -> None:
        _chk_gpr(rt, allow_sp_or_zr=True)
        _chk_gpr(rn, allow_sp_or_zr=True)
        assert imm_bytes >= 0 and imm_bytes % 8 == 0 and (imm_bytes // 8) <= 0xFFF
        self.emit(0xF9000000 | ((imm_bytes // 8) << 10) | (rn << 5) | rt)

    def ldr_w(self, rt: int, rn: int, imm_bytes: int = 0) -> None:
        _chk_gpr(rt)
        _chk_gpr(rn, allow_sp_or_zr=True)
        assert imm_bytes >= 0 and imm_bytes % 4 == 0 and (imm_bytes // 4) <= 0xFFF
        self.emit(0xB9400000 | ((imm_bytes // 4) << 10) | (rn << 5) | rt)

    def ldrh_w(self, rt: int, rn: int, imm_bytes: int = 0) -> None:
        _chk_gpr(rt)
        _chk_gpr(rn, allow_sp_or_zr=True)
        assert imm_bytes >= 0 and imm_bytes % 2 == 0 and (imm_bytes // 2) <= 0xFFF
        self.emit(0x79400000 | ((imm_bytes // 2) << 10) | (rn << 5) | rt)

    def strb_w(self, rt: int, rn: int, imm_bytes: int = 0) -> None:
        _chk_gpr(rt, allow_sp_or_zr=True)
        _chk_gpr(rn, allow_sp_or_zr=True)
        assert 0 <= imm_bytes <= 0xFFF
        self.emit(0x39000000 | (imm_bytes << 10) | (rn << 5) | rt)

    def stp_x_pre(self, rt1: int, rt2: int, rn: int, imm_bytes: int) -> None:
        _chk_gpr(rt1)
        _chk_gpr(rt2)
        _chk_gpr(rn, allow_sp_or_zr=True)
        assert imm_bytes % 8 == 0 and -512 <= imm_bytes <= 504
        imm7 = (imm_bytes // 8) & 0x7F
        self.emit(0xA9800000 | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt1)

    def ldp_x_post(self, rt1: int, rt2: int, rn: int, imm_bytes: int) -> None:
        _chk_gpr(rt1)
        _chk_gpr(rt2)
        _chk_gpr(rn, allow_sp_or_zr=True)
        assert imm_bytes % 8 == 0 and -512 <= imm_bytes <= 504
        imm7 = (imm_bytes // 8) & 0x7F
        self.emit(0xA8C00000 | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt1)

    # --- Loads & Stores (FP / NEON) ---
    def ldr_d(self, vt: int, rn: int, imm_bytes: int = 0) -> None:
        _chk_v(vt)
        _chk_gpr(rn, allow_sp_or_zr=True)
        assert imm_bytes >= 0 and imm_bytes % 8 == 0 and (imm_bytes // 8) <= 0xFFF
        self.emit(0xFD400000 | ((imm_bytes // 8) << 10) | (rn << 5) | vt)

    def str_d(self, vt: int, rn: int, imm_bytes: int = 0) -> None:
        _chk_v(vt)
        _chk_gpr(rn, allow_sp_or_zr=True)
        assert imm_bytes >= 0 and imm_bytes % 8 == 0 and (imm_bytes // 8) <= 0xFFF
        self.emit(0xFD000000 | ((imm_bytes // 8) << 10) | (rn << 5) | vt)

    def ldr_q(self, vt: int, rn: int, imm_bytes: int = 0) -> None:
        _chk_v(vt)
        _chk_gpr(rn, allow_sp_or_zr=True)
        assert imm_bytes >= 0 and imm_bytes % 16 == 0 and (imm_bytes // 16) <= 0xFFF
        self.emit(0x3DC00000 | ((imm_bytes // 16) << 10) | (rn << 5) | vt)

    def str_q(self, vt: int, rn: int, imm_bytes: int = 0) -> None:
        _chk_v(vt)
        _chk_gpr(rn, allow_sp_or_zr=True)
        assert imm_bytes >= 0 and imm_bytes % 16 == 0 and (imm_bytes // 16) <= 0xFFF
        self.emit(0x3D800000 | ((imm_bytes // 16) << 10) | (rn << 5) | vt)

    def ldp_q(self, vt1: int, vt2: int, rn: int, imm_bytes: int = 0) -> None:
        _chk_v(vt1)
        _chk_v(vt2)
        _chk_gpr(rn, allow_sp_or_zr=True)
        assert imm_bytes % 16 == 0 and -1024 <= imm_bytes <= 1008
        imm7 = (imm_bytes // 16) & 0x7F
        self.emit(0xAD400000 | (imm7 << 15) | (vt2 << 10) | (rn << 5) | vt1)

    def stp_q(self, vt1: int, vt2: int, rn: int, imm_bytes: int = 0) -> None:
        _chk_v(vt1)
        _chk_v(vt2)
        _chk_gpr(rn, allow_sp_or_zr=True)
        assert imm_bytes % 16 == 0 and -1024 <= imm_bytes <= 1008
        imm7 = (imm_bytes // 16) & 0x7F
        self.emit(0xAD000000 | (imm7 << 15) | (vt2 << 10) | (rn << 5) | vt1)

    def ldp_q_post(self, vt1: int, vt2: int, rn: int, imm_bytes: int) -> None:
        _chk_v(vt1)
        _chk_v(vt2)
        _chk_gpr(rn, allow_sp_or_zr=True)
        assert imm_bytes % 16 == 0 and -1024 <= imm_bytes <= 1008
        imm7 = (imm_bytes // 16) & 0x7F
        self.emit(0xACC00000 | (imm7 << 15) | (vt2 << 10) | (rn << 5) | vt1)

    def ld1r_2d(self, vt: int, rn: int) -> None:
        """LD1R {Vt.2D}, [Xn]"""
        _chk_v(vt)
        _chk_gpr(rn, allow_sp_or_zr=True)
        self.emit(0x4D40CC00 | (rn << 5) | vt)

    def ld1r_2d_post(self, vt: int, rn: int) -> None:
        """LD1R {Vt.2D}, [Xn], #8"""
        _chk_v(vt)
        _chk_gpr(rn, allow_sp_or_zr=True)
        self.emit(0x4DDFCC00 | (rn << 5) | vt)

    # --- Branches, Calls, System ---
    def b(self, label: str) -> None:
        self.fixups.append((len(self.insns), label, "b26"))
        self.emit(0x14000000)

    def bl(self, label: str) -> None:
        self.fixups.append((len(self.insns), label, "bl26"))
        self.emit(0x94000000)

    def b_cond(self, cond: str, label: str) -> None:
        self.fixups.append((len(self.insns), label, "b19"))
        self.emit(0x54000000 | _COND[cond])

    def cbz(self, rt: int, label: str) -> None:
        _chk_gpr(rt)
        self.fixups.append((len(self.insns), label, "b19"))
        self.emit(0xB4000000 | rt)

    def cbnz(self, rt: int, label: str) -> None:
        _chk_gpr(rt)
        self.fixups.append((len(self.insns), label, "b19"))
        self.emit(0xB5000000 | rt)

    def adr(self, rd: int, label: str) -> None:
        _chk_gpr(rd)
        self.fixups.append((len(self.insns), label, "adr"))
        self.emit(0x10000000 | rd)

    def ret(self) -> None:
        self.emit(0xD65F03C0)

    def svc(self, imm16: int = 0x80) -> None:
        self.emit(0xD4000001 | ((imm16 & 0xFFFF) << 5))

    def isb(self) -> None:
        self.emit(0xD5033FDF)

    def mrs_cntvct(self, rd: int) -> None:
        _chk_gpr(rd)
        self.emit(0xD53BE040 | rd)

    def mrs_cntfrq(self, rd: int) -> None:
        _chk_gpr(rd)
        self.emit(0xD53BE000 | rd)

    # --- Scalar FP (double) ---
    def fcmp_d(self, vn: int, vm: int) -> None:
        _chk_v(vn)
        _chk_v(vm)
        self.emit(0x1E602000 | (vm << 16) | (vn << 5))

    def fmov_x_d(self, rd: int, vn: int) -> None:
        """FMOV Xd, Dn"""
        _chk_gpr(rd)
        _chk_v(vn)
        self.emit(0x9E660000 | (vn << 5) | rd)

    def fmov_d_x(self, vd: int, rn: int) -> None:
        """FMOV Dd, Xn"""
        _chk_v(vd)
        _chk_gpr(rn, allow_sp_or_zr=True)
        self.emit(0x9E670000 | (rn << 5) | vd)

    def fmaxp_d(self, vd: int, vn: int) -> None:
        """FMAXP Dd, Vn.2D"""
        _chk_v(vd)
        _chk_v(vn)
        self.emit(0x7E70F800 | (vn << 5) | vd)

    def fminp_d(self, vd: int, vn: int) -> None:
        """FMINP Dd, Vn.2D"""
        _chk_v(vd)
        _chk_v(vn)
        self.emit(0x7EF0F800 | (vn << 5) | vd)

    def dup_2d_elem0(self, vd: int, vn: int) -> None:
        """DUP Vd.2D, Vn.D[0]"""
        _chk_v(vd)
        _chk_v(vn)
        self.emit(0x4E080400 | (vn << 5) | vd)

    def dup_2d_gpr(self, vd: int, rn: int) -> None:
        """DUP Vd.2D, Xn"""
        _chk_v(vd)
        _chk_gpr(rn, allow_sp_or_zr=True)
        self.emit(0x4E080C00 | (rn << 5) | vd)

    def umov_x_d(self, rd: int, vn: int, idx: int) -> None:
        """UMOV Xd, Vn.D[idx]"""
        _chk_gpr(rd)
        _chk_v(vn)
        assert idx in (0, 1)
        imm5 = 0x08 | (idx << 4)
        self.emit(0x4E003C00 | (imm5 << 16) | (vn << 5) | rd)

    def ins_d_gpr(self, vd: int, idx: int, rn: int) -> None:
        """INS Vd.D[idx], Xn"""
        _chk_v(vd)
        _chk_gpr(rn)
        assert idx in (0, 1)
        imm5 = 0x08 | (idx << 4)
        self.emit(0x4E001C00 | (imm5 << 16) | (rn << 5) | vd)

    # --- NEON .2D / 16B vector instructions ---
    def mov_v(self, vd: int, vn: int) -> None:
        """ORR Vd.16B, Vn.16B, Vn.16B"""
        self.orr_v(vd, vn, vn)

    def movi_zero(self, vd: int) -> None:
        """MOVI Vd.2D, #0"""
        _chk_v(vd)
        self.emit(0x6F00E400 | vd)

    def orr_v(self, vd: int, vn: int, vm: int) -> None:
        _chk_v(vd); _chk_v(vn); _chk_v(vm)
        self.emit(0x4EA01C00 | (vm << 16) | (vn << 5) | vd)

    def and_v(self, vd: int, vn: int, vm: int) -> None:
        _chk_v(vd); _chk_v(vn); _chk_v(vm)
        self.emit(0x4E201C00 | (vm << 16) | (vn << 5) | vd)

    def bsl_v(self, vd: int, vn: int, vm: int) -> None:
        """BSL Vd.16B, Vn.16B, Vm.16B  (Vd = (Vn & Vd) | (Vm & ~Vd))"""
        _chk_v(vd); _chk_v(vn); _chk_v(vm)
        self.emit(0x6E601C00 | (vm << 16) | (vn << 5) | vd)

    def bit_v(self, vd: int, vn: int, vm: int) -> None:
        """BIT Vd.16B, Vn.16B, Vm.16B  (Vd = (Vn & Vm) | (Vd & ~Vm))"""
        _chk_v(vd); _chk_v(vn); _chk_v(vm)
        self.emit(0x6EA01C00 | (vm << 16) | (vn << 5) | vd)

    def bif_v(self, vd: int, vn: int, vm: int) -> None:
        """BIF Vd.16B, Vn.16B, Vm.16B  (Vd = (Vn & ~Vm) | (Vd & Vm))"""
        _chk_v(vd); _chk_v(vn); _chk_v(vm)
        self.emit(0x6EE01C00 | (vm << 16) | (vn << 5) | vd)

    def fadd_2d(self, vd: int, vn: int, vm: int) -> None:
        _chk_v(vd); _chk_v(vn); _chk_v(vm)
        self.emit(0x4E60D400 | (vm << 16) | (vn << 5) | vd)

    def fsub_2d(self, vd: int, vn: int, vm: int) -> None:
        _chk_v(vd); _chk_v(vn); _chk_v(vm)
        self.emit(0x4EE0D400 | (vm << 16) | (vn << 5) | vd)

    def fmul_2d(self, vd: int, vn: int, vm: int) -> None:
        _chk_v(vd); _chk_v(vn); _chk_v(vm)
        self.emit(0x6E60DC00 | (vm << 16) | (vn << 5) | vd)

    def fdiv_2d(self, vd: int, vn: int, vm: int) -> None:
        _chk_v(vd); _chk_v(vn); _chk_v(vm)
        self.emit(0x6E60FC00 | (vm << 16) | (vn << 5) | vd)

    def fmla_2d(self, vd: int, vn: int, vm: int) -> None:
        """Vd += Vn * Vm"""
        _chk_v(vd); _chk_v(vn); _chk_v(vm)
        self.emit(0x4E60CC00 | (vm << 16) | (vn << 5) | vd)

    def fmls_2d(self, vd: int, vn: int, vm: int) -> None:
        """Vd -= Vn * Vm"""
        _chk_v(vd); _chk_v(vn); _chk_v(vm)
        self.emit(0x4EE0CC00 | (vm << 16) | (vn << 5) | vd)

    def fneg_2d(self, vd: int, vn: int) -> None:
        _chk_v(vd); _chk_v(vn)
        self.emit(0x6EE0F800 | (vn << 5) | vd)

    def fabs_2d(self, vd: int, vn: int) -> None:
        _chk_v(vd); _chk_v(vn)
        self.emit(0x4EE0F800 | (vn << 5) | vd)

    def fmax_2d(self, vd: int, vn: int, vm: int) -> None:
        _chk_v(vd); _chk_v(vn); _chk_v(vm)
        self.emit(0x4E60F400 | (vm << 16) | (vn << 5) | vd)

    def fmin_2d(self, vd: int, vn: int, vm: int) -> None:
        _chk_v(vd); _chk_v(vn); _chk_v(vm)
        self.emit(0x4EE0F400 | (vm << 16) | (vn << 5) | vd)

    def fcmgt_2d(self, vd: int, vn: int, vm: int) -> None:
        """Vd = (Vn > Vm) ? ~0 : 0"""
        _chk_v(vd); _chk_v(vn); _chk_v(vm)
        self.emit(0x6EE0E400 | (vm << 16) | (vn << 5) | vd)

    def fcmge_2d(self, vd: int, vn: int, vm: int) -> None:
        """Vd = (Vn >= Vm) ? ~0 : 0"""
        _chk_v(vd); _chk_v(vn); _chk_v(vm)
        self.emit(0x6E60E400 | (vm << 16) | (vn << 5) | vd)

    def frintn_2d(self, vd: int, vn: int) -> None:
        """FRINTN Vd.2D, Vn.2D"""
        _chk_v(vd); _chk_v(vn)
        self.emit(0x4E618800 | (vn << 5) | vd)

    def fcvtns_2d(self, vd: int, vn: int) -> None:
        """FCVTNS Vd.2D, Vn.2D (float64 -> int64 round nearest even)"""
        _chk_v(vd); _chk_v(vn)
        self.emit(0x4E61A800 | (vn << 5) | vd)

    def scvtf_2d(self, vd: int, vn: int) -> None:
        """SCVTF Vd.2D, Vn.2D (int64 -> float64)"""
        _chk_v(vd); _chk_v(vn)
        self.emit(0x4E61D800 | (vn << 5) | vd)

    def add_2d(self, vd: int, vn: int, vm: int) -> None:
        """ADD Vd.2D, Vn.2D, Vm.2D (int64)"""
        _chk_v(vd); _chk_v(vn); _chk_v(vm)
        self.emit(0x4EE08400 | (vm << 16) | (vn << 5) | vd)

    def sub_2d(self, vd: int, vn: int, vm: int) -> None:
        """SUB Vd.2D, Vn.2D, Vm.2D (int64)"""
        _chk_v(vd); _chk_v(vn); _chk_v(vm)
        self.emit(0x6EE08400 | (vm << 16) | (vn << 5) | vd)

    def sshr_2d(self, vd: int, vn: int, shift: int) -> None:
        """SSHR Vd.2D, Vn.2D, #shift"""
        _chk_v(vd); _chk_v(vn)
        assert 1 <= shift <= 64
        immh_immb = 128 - shift
        self.emit(0x4F000400 | (immh_immb << 16) | (vn << 5) | vd)

    def ushr_2d(self, vd: int, vn: int, shift: int) -> None:
        """USHR Vd.2D, Vn.2D, #shift"""
        _chk_v(vd); _chk_v(vn)
        assert 1 <= shift <= 64
        immh_immb = 128 - shift
        self.emit(0x6F000400 | (immh_immb << 16) | (vn << 5) | vd)

    def shl_2d(self, vd: int, vn: int, shift: int) -> None:
        """SHL Vd.2D, Vn.2D, #shift"""
        _chk_v(vd); _chk_v(vn)
        assert 0 <= shift <= 63
        immh_immb = 64 + shift
        self.emit(0x4F005400 | (immh_immb << 16) | (vn << 5) | vd)

    def resolve(self, const_base_rel: int) -> bytes:
        """Patch all branch/ADR fixups and return raw code bytes."""
        self.labels["__CONST_POOL__"] = const_base_rel
        out = list(self.insns)
        for idx, target_name, kind in self.fixups:
            if target_name not in self.labels:
                raise KeyError(f"Unresolved label: {target_name}")
            src_pc = idx * 4
            dst_pc = self.labels[target_name]
            delta = dst_pc - src_pc
            word = out[idx]
            if kind in ("b26", "bl26"):
                imm26 = delta >> 2
                assert -(1 << 25) <= imm26 < (1 << 25), f"b26 out of range: {target_name}"
                out[idx] = word | (imm26 & 0x03FFFFFF)
            elif kind == "b19":
                imm19 = delta >> 2
                assert -(1 << 18) <= imm19 < (1 << 18), f"b19 out of range: {target_name}"
                out[idx] = word | ((imm19 & 0x7FFFF) << 5)
            elif kind == "adr":
                assert -(1 << 20) <= delta < (1 << 20), f"adr out of range: {target_name}"
                immlo = delta & 0x3
                immhi = (delta >> 2) & 0x7FFFF
                out[idx] = word | (immlo << 29) | (immhi << 5)
            else:
                raise ValueError(kind)
        return b"".join(struct.pack("<I", w) for w in out)

    def const_bytes(self) -> bytes:
        return b"".join(struct.pack("<QQ", a, b) for a, b in self.consts)


_COND = {
    "eq": 0x0, "ne": 0x1, "cs": 0x2, "hs": 0x2, "cc": 0x3, "lo": 0x3,
    "mi": 0x4, "pl": 0x5, "vs": 0x6, "vc": 0x7, "hi": 0x8, "ls": 0x9,
    "ge": 0xA, "lt": 0xB, "gt": 0xC, "le": 0xD, "al": 0xE,
}


def build_cds_arm64(out_path: Path = OUT_BIN) -> int:
    a = Arm64Asm()

    # ------------------------------------------------------------------
    # Constant pool (.2d duplicated pairs, accessed via x28 = const_base)
    # Place hot Estrin Taylor tables FIRST (offsets 0..464 <= 1008 for LDP Q!)
    # ------------------------------------------------------------------
    def add_pair_block(prefix: str, vals: list[float]) -> int:
        base = len(a.consts) * 16
        for idx, v in enumerate(vals):
            bits = struct.unpack("<Q", struct.pack("<d", v))[0]
            a.consts.append((bits, bits))
            a.const_labels[f"{prefix}_{idx}"] = base + idx * 16
        return base

    phi_base = add_pair_block(
        "phi",
        [
            1.0, -1.0 / 2.0, 1.0 / 6.0, -1.0 / 24.0,
            1.0 / 120.0, -1.0 / 720.0, 1.0 / 5040.0, -1.0 / 40320.0,
            1.0 / 362880.0, 0.0,
        ],
    )
    psi_base = add_pair_block(
        "psi",
        [
            1.0 / 2.0, -1.0 / 3.0, 1.0 / 8.0, -1.0 / 30.0,
            1.0 / 144.0, -1.0 / 840.0, 1.0 / 5760.0, -1.0 / 45360.0,
            1.0 / 403200.0, 0.0,
        ],
    )
    chi_base = add_pair_block(
        "chi",
        [
            1.0 / 3.0, -1.0 / 4.0, 1.0 / 10.0, -1.0 / 36.0,
            1.0 / 168.0, -1.0 / 960.0, 1.0 / 6480.0, -1.0 / 50400.0,
        ],
    )
    exp_poly_base = add_pair_block(
        "ep",
        [
            1.0 / 2.0, 1.0 / 6.0,
            1.0 / 24.0, 1.0 / 120.0,
            1.0 / 720.0, 1.0 / 5040.0,
            1.0 / 40320.0, 1.0 / 362880.0,
            1.0 / 3628800.0, 1.0 / 39916800.0,
            1.0 / 479001600.0, 1.0 / 6227020800.0,
        ],
    )

    a.add_const_f64("zero", 0.0)
    a.add_const_f64("one", 1.0)
    a.add_const_f64("half", 0.5)
    a.add_const_f64("taylor_thresh", 0.05)
    a.add_const_f64("min_rate", -0.20)
    a.add_const_f64("max_rate", 1.00)
    a.add_const_f64("min_spread", 1e-7)
    a.add_const_f64("max_spread", 2.0)
    a.add_const_f64("max_recovery", 0.95)
    a.add_const_f64("max_coupon", 1.0)
    a.add_const_f64("max_hazard", 10.0)
    a.add_const_f64("half_max_hazard", 5.0)
    a.add_const_f64("f0_eps", 1e-15)
    a.add_const_f64("df_eps", 1e-18)
    a.add_const_f64("lo_init", 1e-8)
    a.add_const_f64("conv_fallback_tol", 1e-12)
    a.add_const_f64("bp1", 1e-4)
    a.add_const_f64("rec1", 0.01)

    # _exp_2d / _exp_4d constants (degree-13 Estrin + Cody-Waite + split-k)
    # Upper clamp at 711.0 prevents 11-bit exponent wrap while allowing natural IEEE-754 +Inf overflow
    # for every x > ln(DBL_MAX) (~709.78271289338397), matching libm exp and triggering EXIT_NONFINITE_OUT.
    a.add_const_f64("exp_min", -745.1332191019412)
    a.add_const_f64("exp_clamp_lo", -746.0)
    a.add_const_f64("exp_ovf_clamp", 711.0)
    a.add_const_f64("inv_ln2", 1.44269504088896340736)
    a.add_const_f64("ln2_hi", 0.69314718055966295651160180568695068359375)
    a.add_const_f64("ln2_lo", 2.8235290563031577122588448175013436025525412068e-13)
    a.add_const_u64("exp_bias", 1023)
    a.add_const_f64("e_c2", 1.0 / 2.0)
    a.add_const_f64("e_c3", 1.0 / 6.0)
    a.add_const_f64("e_c4", 1.0 / 24.0)
    a.add_const_f64("e_c5", 1.0 / 120.0)
    a.add_const_f64("e_c6", 1.0 / 720.0)
    a.add_const_f64("e_c7", 1.0 / 5040.0)
    a.add_const_f64("e_c8", 1.0 / 40320.0)
    a.add_const_f64("e_c9", 1.0 / 362880.0)
    a.add_const_f64("e_c10", 1.0 / 3628800.0)
    a.add_const_f64("e_c11", 1.0 / 39916800.0)
    a.add_const_f64("e_c12", 1.0 / 479001600.0)
    a.add_const_f64("e_c13", 1.0 / 6227020800.0)

    # _ln_2d constants (branchless 2^54 subnormal-safe)
    a.add_const_u64("min_norm_bits", 0x0010000000000000)
    a.add_const_f64("two54", 18014398509481984.0)
    a.add_const_u64("bias_sub", 1077)
    a.add_const_u64("mant_mask", 0x000FFFFFFFFFFFFF)
    a.add_const_u64("one_bits", 0x3FF0000000000000)
    a.add_const_f64("sqrt2", 1.41421356237309504880)
    a.add_const_f64("ln_c1", 1.0 / 3.0)
    a.add_const_f64("ln_c2", 1.0 / 5.0)
    a.add_const_f64("ln_c3", 1.0 / 7.0)
    a.add_const_f64("ln_c4", 1.0 / 9.0)
    a.add_const_f64("ln_c5", 1.0 / 11.0)
    a.add_const_f64("ln_c6", 1.0 / 13.0)
    a.add_const_f64("ln_c7", 1.0 / 15.0)
    a.add_const_f64("ln_c8", 1.0 / 17.0)
    a.add_const_f64("ln_c9", 1.0 / 19.0)

    # ------------------------------------------------------------------
    # Stack frame layout in _start (16-byte aligned, ~8,192 bytes)
    # ------------------------------------------------------------------
    # [sp + 0 .. 287]   : stat buffers (in_sb at 0, out_sb at 144)
    # [sp + 288 .. 511] : state scalars (28 * 8 = 224 bytes)
    # [sp + 512 .. 2559]: r_cur[64] (64 * 32B = 2048B)
    # [sp + 2560 .. 4607]: r_bump[64] (2048B)
    # [sp + 4608 .. 4863]: s_cur[8] (256B)
    # [sp + 4864 .. 5119]: s_bump[8] (256B)
    # [sp + 5120 .. 5375]: lam[8] (256B)
    # [sp + 5376 .. 5631]: surv[8] (256B)
    # [sp + 5632 .. 5887]: prot_c[8] (256B)
    # [sp + 5888 .. 6143]: rpv_c[8] (256B)
    # [sp + 6144 .. 6399]: p_c[8] (256B)
    # [sp + 6400 .. 6655]: pb[8] (256B)
    # [sp + 6656 .. 6911]: rb[8] (256B)
    # [sp + 6912 .. 7167]: pcb[8] (256B)
    # [sp + 7168 .. 7679]: per-batch 32B vectors:
    #   rec(7168), lgd(7200), cpn(7232), notl(7264), upf_t(7296),
    #   tmpA/B(7328), lgd_b(7360), cva_acc(7392), max_res(7424),
    #   boot_p_prev(7456), boot_prot_prev(7488), boot_rpv_prev(7520), boot_surv_prev(7552),
    #   boot_lo(7584), boot_hi(7616), boot_sk(7648), boot_lgd(7680),
    #   boot_pk(7712), boot_rk(7744), boot_pend(7776)
    FRAME_SIZE = 8192

    S_IN_SB = 0
    S_OUT_SB = 144
    S_IN_FD = 288
    S_OUT_FD = 296
    S_IN_BUF = 304
    S_IN_SIZE = 312
    S_IN_MAPLEN = 320
    S_OUT_BUF = 328
    S_OUT_SIZE = 336
    S_OUT_MAPLEN = 344
    S_N = 352
    S_K = 360
    S_M = 368
    S_TARGET = 376
    S_FLAGS = 384
    S_T0 = 392
    S_FREQ = 400
    S_N_OUT_DOUBLES = 408
    # Input array base pointers (precomputed once before compute loop)
    S_DT_PTR = 416
    S_ACC_PTR = 424
    S_PDT_PTR = 432
    S_EE_PTR = 440
    S_PEND_PTR = 448
    S_RFWD_PTR = 456
    S_SPR_PTR = 464
    S_REC_PTR = 472
    S_CPN_PTR = 480
    S_NOTL_PTR = 488
    # Output base pointer
    S_OUT_DATA = 496

    # Hot per-batch & bootstrap 32B vectors placed at 512..1008 (single-insn LDP/STP Q!)
    B_BOOT_PPREV = 512
    B_BOOT_PROTPREV = 544
    B_BOOT_RPVPREV = 576
    B_BOOT_SURVPREV = 608
    B_BOOT_LO = 640
    B_BOOT_HI = 672
    B_BOOT_SK = 704
    B_BOOT_LGD = 736
    B_BOOT_PK = 768
    B_BOOT_RK = 800
    B_BOOT_PEND = 832
    B_REC = 864
    B_LGD = 896
    B_CPN = 928
    B_NOTL = 960
    B_UPF_T = 992
    B_LGD_B = 1024

    # Local 32-byte-per-entry arrays
    B_R_CUR = 1056
    B_R_BUMP = 3104
    B_S_CUR = 5152
    B_S_BUMP = 5408
    B_LAM = 5664
    B_SURV = 5920
    B_PROT_C = 6176
    B_RPV_C = 6432
    B_P_C = 6688
    B_PB = 6944
    B_RB = 7200
    B_PCB = 7456

    # Helpers to address stack offsets > 4095 via scratch x9
    def sp_addr(rd: int, off: int) -> None:
        a.add_sp_big(rd, SP, off)

    def ldp_sp(vt1: int, vt2: int, off: int, tmp: int = 9) -> None:
        if off <= 1008:
            a.ldp_q(vt1, vt2, SP, off)
        else:
            a.add_sp_big(tmp, SP, off)
            a.ldp_q(vt1, vt2, tmp, 0)

    def stp_sp(vt1: int, vt2: int, off: int, tmp: int = 9) -> None:
        if off <= 1008:
            a.stp_q(vt1, vt2, SP, off)
        else:
            a.add_sp_big(tmp, SP, off)
            a.stp_q(vt1, vt2, tmp, 0)

    # ==================================================================
    # ENTRY POINT: _start(x0=argc, x1=argv)
    # ==================================================================
    a.label("_start")
    a.sub_sp_big(SP, SP, FRAME_SIZE)
    a.adr(28, "__CONST_POOL__")  # x28 = const pool base (callee-saved global!)

    # Save argv in x19, check argc == 3
    a.mov_reg(19, 1)
    a.cmp_imm(0, 3)
    a.b_cond("eq", "args_ok")
    a.movz(0, EXIT_USAGE)
    a.b("exit_now")

    a.label("args_ok")
    # Initialize fd/buf sentinels so cleanup knows what's open
    a.movn(9, 0)  # -1
    a.str_x(9, SP, S_IN_FD)
    a.str_x(9, SP, S_OUT_FD)
    a.str_x(XZR, SP, S_IN_BUF)
    a.str_x(XZR, SP, S_OUT_BUF)

    # 1. open(argv[1], O_RDONLY, 0)
    a.ldr_x(0, 19, 8)
    a.movz(1, O_RDONLY)
    a.movz(2, 0)
    a.movz(16, SYS_OPEN)
    a.svc()
    a.b_cond("cc", "in_open_ok")
    a.movz(0, EXIT_OPEN_IN)
    a.b("exit_now")

    a.label("in_open_ok")
    a.str_x(0, SP, S_IN_FD)

    # 2. fstat64(in_fd, &in_sb)
    a.add_imm(1, SP, S_IN_SB)
    a.movz(16, SYS_FSTAT64)
    a.svc()
    a.b_cond("cc", "in_stat_ok")
    a.movz(0, EXIT_STAT_IN)
    a.b("cleanup_exit")

    a.label("in_stat_ok")
    # Check S_ISREG: (st_mode & 0xF000) == 0x8000
    a.ldrh_w(9, SP, S_IN_SB + 4)
    a.movz(10, 0xF000)
    a.and_reg(9, 9, 10)
    a.movz(10, 0x8000)
    a.cmp_reg(9, 10)
    a.b_cond("eq", "in_isreg_ok")
    a.movz(0, EXIT_STAT_IN)
    a.b("cleanup_exit")

    a.label("in_isreg_ok")
    # Check 64 <= st_size <= 256 MiB
    a.ldr_x(20, SP, S_IN_SB + 96)  # x20 = in_size
    a.cmp_imm(20, 64)
    a.b_cond("ge", "in_sz_ge64")
    a.movz(0, EXIT_BAD_SIZE)
    a.b("cleanup_exit")

    a.label("in_sz_ge64")
    a.movz(10, 0x2000, 16)  # 0x20000000 = 512 MiB (accommodates MAX_CURVES=1,000,000 at K=41, M=5)
    a.cmp_reg(20, 10)
    a.b_cond("le", "in_sz_ok")
    a.movz(0, EXIT_BAD_SIZE)
    a.b("cleanup_exit")

    a.label("in_sz_ok")
    a.str_x(20, SP, S_IN_SIZE)

    # 3. Hardening Rule #1: open(argv[2], O_WRONLY|O_CREAT, 0644) — NO O_TRUNC!
    a.ldr_x(0, 19, 16)
    a.movz(1, O_WRONLY_CREAT)
    a.movz(2, 0o644)
    a.movz(16, SYS_OPEN)
    a.svc()
    a.b_cond("cc", "out_open_ok")
    a.movz(0, EXIT_OPEN_OUT)
    a.b("cleanup_exit")

    a.label("out_open_ok")
    a.str_x(0, SP, S_OUT_FD)

    # fstat64(out_fd, &out_sb) fail-closed
    a.add_imm(1, SP, S_OUT_SB)
    a.movz(16, SYS_FSTAT64)
    a.svc()
    a.b_cond("cc", "out_stat_ok")
    a.movz(0, EXIT_OPEN_OUT)
    a.b("cleanup_exit")

    a.label("out_stat_ok")
    # Compare (out_sb.st_dev == in_sb.st_dev && out_sb.st_ino == in_sb.st_ino)
    a.ldr_w(9, SP, S_IN_SB + 0)
    a.ldr_w(10, SP, S_OUT_SB + 0)
    a.cmp_reg(9, 10)
    a.b_cond("ne", "no_alias")
    a.ldr_x(9, SP, S_IN_SB + 8)
    a.ldr_x(10, SP, S_OUT_SB + 8)
    a.cmp_reg(9, 10)
    a.b_cond("ne", "no_alias")
    a.movz(0, EXIT_ALIAS)
    a.b("cleanup_exit")

    a.label("no_alias")
    # 4. Hardening Rule #2: mmap private anonymous copy of input & read() loop
    # map_len = (in_size + 16383) & ~16383
    a.movz(10, 16383)
    a.add_reg(21, 20, 10)
    a.mov_imm64(11, ~16383 & 0xFFFFFFFFFFFFFFFF)
    a.and_reg(21, 21, 11)  # x21 = in_map_len
    a.str_x(21, SP, S_IN_MAPLEN)

    a.movz(0, 0)
    a.mov_reg(1, 21)
    a.movz(2, PROT_RW)
    a.movz(3, MAP_PRIV_ANON)
    a.movn(4, 0)  # -1
    a.movz(5, 0)
    a.movz(16, SYS_MMAP)
    a.svc()
    a.b_cond("cc", "in_mmap_ok")
    a.movz(0, EXIT_MMAP)
    a.b("cleanup_exit")

    a.label("in_mmap_ok")
    a.str_x(0, SP, S_IN_BUF)
    a.mov_reg(22, 0)  # x22 = in_buf
    a.movz(23, 0)     # x23 = got

    a.label("read_loop")
    a.cmp_reg(23, 20)
    a.b_cond("hs", "read_done")
    a.ldr_x(0, SP, S_IN_FD)
    a.add_reg(1, 22, 23)
    a.sub_reg(2, 20, 23)
    a.movz(16, SYS_READ)
    a.svc()
    a.b_cond("cc", "read_ok")
    a.cmp_imm(0, EINTR)
    a.b_cond("eq", "read_loop")
    a.movz(0, EXIT_READ_IN)
    a.b("cleanup_exit")

    a.label("read_ok")
    a.cbnz(0, "read_adv")
    a.movz(0, EXIT_READ_IN)
    a.b("cleanup_exit")

    a.label("read_adv")
    a.add_reg(23, 23, 0)
    a.b("read_loop")

    # ------------------------------------------------------------------
    # 5. Validate Header & Input Domain + Finiteness (from private copy!)
    # ------------------------------------------------------------------
    a.label("read_done")
    # Header: magic(0), version(8), N(16), K(24), M(32), target(40), flags(48), reserved(56)
    a.ldr_x(9, 22, 0)
    a.mov_imm64(10, CDS_INPUT_MAGIC)
    a.cmp_reg(9, 10)
    a.b_cond("ne", "err_bad_header")
    a.ldr_x(9, 22, 8)
    a.cmp_imm(9, CDS_ABI_VERSION)
    a.b_cond("ne", "err_bad_header")
    a.ldr_x(9, 22, 56)
    a.cbnz(9, "err_bad_header")

    a.ldr_x(19, 22, 16)  # x19 = N
    a.ldr_x(23, 22, 24)  # x23 = K
    a.ldr_x(24, 22, 32)  # x24 = M
    a.ldr_x(25, 22, 40)  # x25 = target
    a.ldr_x(26, 22, 48)  # x26 = flags
    a.str_x(19, SP, S_N)
    a.str_x(23, SP, S_K)
    a.str_x(24, SP, S_M)
    a.str_x(25, SP, S_TARGET)
    a.str_x(26, SP, S_FLAGS)

    # Check flags in {0, 1}
    a.cmp_imm(26, 1)
    a.b_cond("hi", "err_bad_header")
    # Check 1 <= N <= MAX_CURVES
    a.cbz(19, "err_bad_domain")
    a.mov_imm64(10, MAX_CURVES)
    a.cmp_reg(19, 10)
    a.b_cond("hi", "err_bad_domain")

    # Branch on flags == 1 (math probe) vs flags == 0 (normal CDS)
    a.cbnz(26, "validate_math_probe")

    # Normal mode dimension checks
    a.cbz(23, "err_bad_domain")
    a.cmp_imm(23, MAX_INTERVALS)
    a.b_cond("hi", "err_bad_domain")
    a.cbz(24, "err_bad_domain")
    a.cmp_imm(24, MAX_PILLARS)
    a.b_cond("hi", "err_bad_domain")
    a.cmp_reg(25, 24)
    a.b_cond("hs", "err_bad_domain")

    # Exact file size check: 64 + (4*K + M)*8 + (K + M + 3)*N*8
    a.lsl_imm(9, 23, 2)       # 4*K
    a.add_reg(9, 9, 24)       # 4*K + M
    a.lsl_imm(9, 9, 3)        # (4*K + M)*8
    a.add_reg(10, 23, 24)     # K + M
    a.add_imm(10, 10, 3)      # K + M + 3
    a.mul(10, 10, 19)         # (K + M + 3)*N
    a.lsl_imm(10, 10, 3)
    a.add_reg(9, 9, 10)
    a.add_imm(9, 9, 64)
    a.cmp_reg(20, 9)
    a.b_cond("ne", "err_bad_size")

    # Compute & store input section pointers
    a.add_imm(11, 22, 64)
    a.str_x(11, SP, S_DT_PTR)
    a.add_reg(11, 11, 23, lsl=3)
    a.str_x(11, SP, S_ACC_PTR)
    a.add_reg(11, 11, 23, lsl=3)
    a.str_x(11, SP, S_PDT_PTR)
    a.add_reg(11, 11, 23, lsl=3)
    a.str_x(11, SP, S_EE_PTR)
    a.add_reg(11, 11, 23, lsl=3)
    a.str_x(11, SP, S_PEND_PTR)
    a.add_reg(11, 11, 24, lsl=3)
    a.str_x(11, SP, S_RFWD_PTR)
    a.mul(12, 23, 19)
    a.add_reg(11, 11, 12, lsl=3)
    a.str_x(11, SP, S_SPR_PTR)
    a.mul(12, 24, 19)
    a.add_reg(11, 11, 12, lsl=3)
    a.str_x(11, SP, S_REC_PTR)
    a.add_reg(11, 11, 19, lsl=3)
    a.str_x(11, SP, S_CPN_PTR)
    a.add_reg(11, 11, 19, lsl=3)
    a.str_x(11, SP, S_NOTL_PTR)

    # Validate schedule arrays: finiteness + domain
    # dt[0..K-1] finite & > 0
    a.ldr_x(0, SP, S_DT_PTR)
    a.mov_reg(1, 23)
    a.bl("_check_finite_arr")
    a.cbnz(0, "err_nonfinite_in")
    a.ldr_x(0, SP, S_ACC_PTR)
    a.mov_reg(1, 23)
    a.bl("_check_finite_arr")
    a.cbnz(0, "err_nonfinite_in")
    a.ldr_x(0, SP, S_PDT_PTR)
    a.mov_reg(1, 23)
    a.bl("_check_finite_arr")
    a.cbnz(0, "err_nonfinite_in")
    a.ldr_x(0, SP, S_EE_PTR)
    a.mov_reg(1, 23)
    a.bl("_check_finite_arr")
    a.cbnz(0, "err_nonfinite_in")

    # Domain check on dt > 0, acc >= 0, pdt >= 0, ee >= 0
    a.ldr_d(1, 28, a.coff("zero"))
    a.movz(9, 0)
    a.ldr_x(10, SP, S_DT_PTR)
    a.ldr_x(11, SP, S_ACC_PTR)
    a.ldr_x(12, SP, S_PDT_PTR)
    a.ldr_x(13, SP, S_EE_PTR)
    a.label("val_sched_loop")
    a.cmp_reg(9, 23)
    a.b_cond("hs", "val_pend")
    a.ldr_d(0, 10, 0); a.fcmp_d(0, 1); a.b_cond("le", "err_bad_domain")
    a.ldr_d(0, 11, 0); a.fcmp_d(0, 1); a.b_cond("lt", "err_bad_domain")
    a.ldr_d(0, 12, 0); a.fcmp_d(0, 1); a.b_cond("lt", "err_bad_domain")
    a.ldr_d(0, 13, 0); a.fcmp_d(0, 1); a.b_cond("lt", "err_bad_domain")
    a.add_imm(10, 10, 8); a.add_imm(11, 11, 8); a.add_imm(12, 12, 8); a.add_imm(13, 13, 8)
    a.add_imm(9, 9, 1)
    a.b("val_sched_loop")

    # Validate pillar_end strictly increasing, ending at K
    a.label("val_pend")
    a.ldr_x(10, SP, S_PEND_PTR)
    a.movz(9, 0)   # k
    a.movz(11, 0)  # prev_end
    a.label("val_pend_loop")
    a.cmp_reg(9, 24)
    a.b_cond("hs", "val_pend_end")
    a.ldr_x(12, 10, 0)
    a.cmp_reg(12, 11)
    a.b_cond("ls", "err_bad_domain")
    a.cmp_reg(12, 23)
    a.b_cond("hi", "err_bad_domain")
    a.mov_reg(11, 12)
    a.add_imm(10, 10, 8)
    a.add_imm(9, 9, 1)
    a.b("val_pend_loop")
    a.label("val_pend_end")
    a.cmp_reg(11, 23)
    a.b_cond("ne", "err_bad_domain")

    # Validate all curve float64 arrays are finite first: (K + M + 3)*N doubles starting at r_fwd
    a.ldr_x(0, SP, S_RFWD_PTR)
    a.add_reg(1, 23, 24)
    a.add_imm(1, 1, 3)
    a.mul(1, 1, 19)
    a.bl("_check_finite_arr")
    a.cbnz(0, "err_nonfinite_in")

    # Domain checks on r_fwd, spreads, rec, cpn, notl
    a.ldr_x(10, SP, S_RFWD_PTR)
    a.mul(11, 23, 19)
    a.ldr_d(1, 28, a.coff("min_rate"))
    a.ldr_d(2, 28, a.coff("max_rate"))
    a.label("val_r_loop")
    a.cbz(11, "val_s_init")
    a.ldr_d(0, 10, 0)
    a.fcmp_d(0, 1); a.b_cond("lt", "err_bad_domain")
    a.fcmp_d(0, 2); a.b_cond("gt", "err_bad_domain")
    a.add_imm(10, 10, 8); a.sub_imm(11, 11, 1)
    a.b("val_r_loop")

    a.label("val_s_init")
    a.ldr_x(10, SP, S_SPR_PTR)
    a.mul(11, 24, 19)
    a.ldr_d(1, 28, a.coff("min_spread"))
    a.ldr_d(2, 28, a.coff("max_spread"))
    a.label("val_s_loop")
    a.cbz(11, "val_rcn_init")
    a.ldr_d(0, 10, 0)
    a.fcmp_d(0, 1); a.b_cond("lt", "err_bad_domain")
    a.fcmp_d(0, 2); a.b_cond("gt", "err_bad_domain")
    a.add_imm(10, 10, 8); a.sub_imm(11, 11, 1)
    a.b("val_s_loop")

    a.label("val_rcn_init")
    a.ldr_x(10, SP, S_REC_PTR)
    a.ldr_x(11, SP, S_CPN_PTR)
    a.ldr_x(12, SP, S_NOTL_PTR)
    a.mov_reg(13, 19)
    a.ldr_d(1, 28, a.coff("zero"))
    a.ldr_d(2, 28, a.coff("max_recovery"))
    a.ldr_d(3, 28, a.coff("max_coupon"))
    a.label("val_rcn_loop")
    a.cbz(13, "alloc_output_normal")
    a.ldr_d(0, 10, 0); a.fcmp_d(0, 1); a.b_cond("lt", "err_bad_domain"); a.fcmp_d(0, 2); a.b_cond("gt", "err_bad_domain")
    a.ldr_d(0, 11, 0); a.fcmp_d(0, 1); a.b_cond("lt", "err_bad_domain"); a.fcmp_d(0, 3); a.b_cond("gt", "err_bad_domain")
    a.ldr_d(0, 12, 0); a.fcmp_d(0, 1); a.b_cond("le", "err_bad_domain")
    a.add_imm(10, 10, 8); a.add_imm(11, 11, 8); a.add_imm(12, 12, 8); a.sub_imm(13, 13, 1)
    a.b("val_rcn_loop")

    # Output double count for normal mode: (3*M + 11)*N
    a.label("alloc_output_normal")
    a.add_reg(9, 24, 24)
    a.add_reg(9, 9, 24)   # 3*M
    a.add_imm(9, 9, 11)   # 3*M + 11
    a.mul(9, 9, 19)
    a.str_x(9, SP, S_N_OUT_DOUBLES)
    a.b("alloc_output_common")

    # --- Math probe validation ---
    a.label("validate_math_probe")
    a.orr_reg(9, 23, 24)
    a.orr_reg(9, 9, 25)
    a.cbnz(9, "err_bad_header")
    a.lsl_imm(9, 19, 4)   # 2*N*8
    a.add_imm(9, 9, 64)
    a.cmp_reg(20, 9)
    a.b_cond("ne", "err_bad_size")
    # Check all 2*N finite
    a.add_imm(0, 22, 64)
    a.lsl_imm(1, 19, 1)
    a.bl("_check_finite_arr")
    a.cbnz(0, "err_nonfinite_in")
    # Check ln_in[0..N-1] > 0.0
    a.add_imm(10, 22, 64)
    a.add_reg(10, 10, 19, lsl=3)
    a.mov_reg(11, 19)
    a.ldr_d(1, 28, a.coff("zero"))
    a.label("val_ln_loop")
    a.cbz(11, "alloc_output_probe")
    a.ldr_d(0, 10, 0)
    a.fcmp_d(0, 1); a.b_cond("le", "err_bad_domain")
    a.add_imm(10, 10, 8); a.sub_imm(11, 11, 1)
    a.b("val_ln_loop")

    a.label("alloc_output_probe")
    a.lsl_imm(9, 19, 1)
    a.str_x(9, SP, S_N_OUT_DOUBLES)

    # ------------------------------------------------------------------
    # 6. Allocate + Pre-touch Output Buffer, Start CNTVCT_EL0 Timer
    # ------------------------------------------------------------------
    a.label("alloc_output_common")
    a.ldr_x(9, SP, S_N_OUT_DOUBLES)
    a.lsl_imm(10, 9, 3)
    a.add_imm(10, 10, 64)   # out_size
    a.str_x(10, SP, S_OUT_SIZE)

    a.movz(11, 16383)
    a.add_reg(12, 10, 11)
    a.mov_imm64(13, ~16383 & 0xFFFFFFFFFFFFFFFF)
    a.and_reg(12, 12, 13)   # out_map_len
    a.str_x(12, SP, S_OUT_MAPLEN)

    a.movz(0, 0)
    a.mov_reg(1, 12)
    a.movz(2, PROT_RW)
    a.movz(3, MAP_PRIV_ANON)
    a.movn(4, 0)
    a.movz(5, 0)
    a.movz(16, SYS_MMAP)
    a.svc()
    a.b_cond("cc", "out_mmap_ok")
    a.movz(0, EXIT_MMAP)
    a.b("cleanup_exit")

    a.label("out_mmap_ok")
    a.str_x(0, SP, S_OUT_BUF)
    a.add_imm(1, 0, 64)
    a.str_x(1, SP, S_OUT_DATA)

    # Matched pre-touch of output pages (16 KB stride + last byte)
    a.ldr_x(10, SP, S_OUT_SIZE)
    a.movz(11, 0)
    a.label("pretouch_loop")
    a.cmp_reg(11, 10)
    a.b_cond("hs", "pretouch_last")
    a.add_reg(12, 0, 11)
    a.strb_w(XZR, 12, 0)
    a.add_imm(11, 11, 4, shift12=True)  # += 16384
    a.b("pretouch_loop")
    a.label("pretouch_last")
    a.sub_imm(12, 10, 1)
    a.add_reg(12, 0, 12)
    a.strb_w(XZR, 12, 0)

    # Start timer (identical boundary to cds_c / cds_c_simd)
    a.mrs_cntfrq(9)
    a.str_x(9, SP, S_FREQ)
    a.isb()
    a.mrs_cntvct(9)
    a.str_x(9, SP, S_T0)

    a.ldr_x(26, SP, S_FLAGS)
    a.cbnz(26, "run_math_probe")

    # ==================================================================
    # 7A. MAIN 4-CURVE DUAL-BANK NEON CDS COMPUTE LOOP
    # ==================================================================
    # Persistent loop state:
    #   x19 = N, x20 = i (0, 4, 8, ...), x21 = rem (min(4, N - i))
    #   x23 = K, x24 = M, x25 = target, x28 = const_base
    a.movz(20, 0)

    a.label("batch_loop")
    a.cmp_reg(20, 19)
    a.b_cond("hs", "compute_done")

    # rem = min(4, N - i)
    a.sub_reg(21, 19, 20)
    a.cmp_imm(21, 4)
    a.b_cond("ls", "rem_ready")
    a.movz(21, 4)
    a.label("rem_ready")

    # Load r_cur[0..K-1] (4 curves per interval into B_R_CUR + j*32)
    a.ldr_x(22, SP, S_RFWD_PTR)
    a.add_reg(22, 22, 20, lsl=3)   # &r_fwd[0*N + i]
    a.lsl_imm(27, 19, 3)           # row stride = N * 8
    a.add_sp_big(26, SP, B_R_CUR)  # dst
    a.mov_reg(14, 23)              # j_rem = K
    a.label("load_r_loop")
    a.mov_reg(0, 22)
    a.mov_reg(1, 21)
    a.bl("_load4_2d")              # returns v0, v1
    a.stp_q(0, 1, 26, 0)
    a.add_reg(22, 22, 27)
    a.add_imm(26, 26, 32)
    a.sub_imm(14, 14, 1)
    a.cbnz(14, "load_r_loop")

    # Load s_cur[0..M-1] into B_S_CUR
    a.ldr_x(22, SP, S_SPR_PTR)
    a.add_reg(22, 22, 20, lsl=3)
    a.add_sp_big(26, SP, B_S_CUR)
    a.mov_reg(14, 24)
    a.label("load_s_loop")
    a.mov_reg(0, 22)
    a.mov_reg(1, 21)
    a.bl("_load4_2d")
    a.stp_q(0, 1, 26, 0)
    a.add_reg(22, 22, 27)
    a.add_imm(26, 26, 32)
    a.sub_imm(14, 14, 1)
    a.cbnz(14, "load_s_loop")

    # Load rec, compute lgd = 1 - rec, load cpn, load notl
    a.ldr_x(0, SP, S_REC_PTR); a.add_reg(0, 0, 20, lsl=3); a.mov_reg(1, 21); a.bl("_load4_2d")
    stp_sp(0, 1, B_REC)
    a.ldr_q(2, 28, a.coff("one"))
    a.fsub_2d(0, 2, 0); a.fsub_2d(1, 2, 1)
    stp_sp(0, 1, B_LGD)

    a.ldr_x(0, SP, S_CPN_PTR); a.add_reg(0, 0, 20, lsl=3); a.mov_reg(1, 21); a.bl("_load4_2d")
    stp_sp(0, 1, B_CPN)

    a.ldr_x(0, SP, S_NOTL_PTR); a.add_reg(0, 0, 20, lsl=3); a.mov_reg(1, 21); a.bl("_load4_2d")
    stp_sp(0, 1, B_NOTL)

    # ------------------------------------------------------------------
    # Base Bootstrap: pillars [0, M)
    # ------------------------------------------------------------------
    a.ldr_q(0, 28, a.coff("one"))
    a.mov_v(1, 0)
    stp_sp(0, 1, B_BOOT_PPREV)
    stp_sp(0, 1, B_BOOT_SURVPREV)
    a.movi_zero(0); a.movi_zero(1)
    stp_sp(0, 1, B_BOOT_PROTPREV)
    stp_sp(0, 1, B_BOOT_RPVPREV)
    ldp_sp(0, 1, B_LGD)
    stp_sp(0, 1, B_BOOT_LGD)

    # _bootstrap_4d(x0=r_base, x1=s_base, x2=start_p, x3=end_p, x4=lam_out, x5=surv_out, x6=prot_out, x7=rpv_out, x8=p_out)
    a.add_sp_big(0, SP, B_R_CUR)
    a.add_sp_big(1, SP, B_S_CUR)
    a.movz(2, 0)
    a.mov_reg(3, 24)
    a.add_sp_big(4, SP, B_LAM)
    a.add_sp_big(5, SP, B_SURV)
    a.add_sp_big(6, SP, B_PROT_C)
    a.add_sp_big(7, SP, B_RPV_C)
    a.add_sp_big(8, SP, B_P_C)
    a.bl("_bootstrap_4d")
    a.cbnz(0, "compute_error")

    # Store hazard[0..M-1], survival[0..M-1], compute max_par_resid
    a.ldr_x(22, SP, S_OUT_DATA)     # out_haz base
    a.mul(14, 24, 19)               # M * N
    a.add_reg(26, 22, 14, lsl=3)    # out_surv base
    a.add_reg(22, 22, 20, lsl=3)    # &out_haz[0*N + i]
    a.add_reg(26, 26, 20, lsl=3)    # &out_surv[0*N + i]
    a.lsl_imm(27, 19, 3)            # stride N*8

    a.movi_zero(14); a.movi_zero(15)  # max_res_A, max_res_B
    ldp_sp(12, 13, B_LGD)             # lgd_A, lgd_B
    a.movz(15, 0)  # k
    a.label("store_hs_loop")
    a.cmp_reg(15, 24)
    a.b_cond("hs", "store_hs_done")
    a.lsl_imm(10, 15, 5)  # k*32
    a.add_sp_big(11, SP, B_LAM); a.add_reg(11, 11, 10); a.ldp_q(0, 1, 11, 0)
    a.mov_reg(0, 22); a.mov_reg(1, 21); a.bl("_store4_2d")
    a.add_sp_big(11, SP, B_SURV); a.add_reg(11, 11, 10); a.ldp_q(0, 1, 11, 0)
    a.mov_reg(0, 26); a.mov_reg(1, 21); a.bl("_store4_2d")

    # max_res = max(max_res, |(lgd*prot_c[k])/rpv_c[k] - s_cur[k]|)
    a.add_sp_big(11, SP, B_PROT_C); a.add_reg(11, 11, 10); a.ldp_q(2, 3, 11, 0)
    a.add_sp_big(11, SP, B_RPV_C);  a.add_reg(11, 11, 10); a.ldp_q(4, 5, 11, 0)
    a.add_sp_big(11, SP, B_S_CUR);  a.add_reg(11, 11, 10); a.ldp_q(6, 7, 11, 0)
    a.fmul_2d(2, 2, 12); a.fmul_2d(3, 3, 13)
    a.fdiv_2d(2, 2, 4);  a.fdiv_2d(3, 3, 5)
    a.fsub_2d(2, 2, 6);  a.fsub_2d(3, 3, 7)
    a.fabs_2d(2, 2);     a.fabs_2d(3, 3)
    a.fmax_2d(14, 14, 2); a.fmax_2d(15, 15, 3)

    a.add_reg(22, 22, 27)
    a.add_reg(26, 26, 27)
    a.add_imm(15, 15, 1)
    a.b("store_hs_loop")

    a.label("store_hs_done")
    # Save max_res directly to out_resid: offset = (3*M + 8)*N + i
    a.mov_v(0, 14); a.mov_v(1, 15)
    a.add_reg(9, 24, 24); a.add_reg(9, 9, 24); a.add_imm(9, 9, 8)
    a.mul(9, 9, 19); a.add_reg(9, 9, 20)
    a.ldr_x(10, SP, S_OUT_DATA); a.add_reg(0, 10, 9, lsl=3)
    a.mov_reg(1, 21); a.bl("_store4_2d")

    # ------------------------------------------------------------------
    # Unilateral CVA pass over all M pillars / K intervals (fast value-only!)
    # ------------------------------------------------------------------
    a.ldr_q(2, 28, a.coff("one")); a.mov_v(3, 2)  # p_A, p_B = 1.0
    a.movi_zero(4); a.movi_zero(5)                # cva_A, cva_B = 0.0
    a.ldr_q(13, 28, a.coff("one"))
    a.movz(15, 0)  # k = 0
    a.movz(12, 0)  # j0 = 0
    a.ldr_x(22, SP, S_PEND_PTR)
    a.label("cva_pillar_loop")
    a.cmp_reg(15, 24)
    a.b_cond("hs", "cva_done")
    a.ldr_x(13, 22, 0)  # j1 = pend[k]
    a.add_imm(22, 22, 8)
    a.lsl_imm(10, 15, 5)
    a.add_sp_big(11, SP, B_LAM); a.add_reg(11, 11, 10); a.ldp_q(0, 1, 11, 0)  # lam_A, lam_B

    # Loop j from x12 to x13
    a.ldr_x(26, SP, S_DT_PTR); a.add_reg(26, 26, 12, lsl=3)
    a.ldr_x(27, SP, S_EE_PTR); a.add_reg(27, 27, 12, lsl=3)
    a.add_sp_big(14, SP, B_R_CUR); a.add_reg(14, 14, 12, lsl=5)
    a.sub_reg(11, 13, 12)  # cnt = j1 - j0
    a.label("cva_j_loop")
    a.ld1r_2d_post(14, 26)         # dt, x26 += 8
    a.ldp_q_post(16, 17, 14, 32)   # r_A, r_B, x14 += 32
    a.fadd_2d(16, 16, 0); a.fadd_2d(17, 17, 1)
    a.fmul_2d(16, 16, 14); a.fmul_2d(17, 17, 14)  # u_A, u_B

    # Fast check max(|u|) < 0.05 (straight-line fallthrough on 92.8% of intervals)
    a.fabs_2d(18, 16); a.fabs_2d(19, 17)
    a.fmax_2d(20, 18, 19); a.fmaxp_d(20, 20)
    a.ldr_d(21, 28, a.coff("taylor_thresh"))
    a.fcmp_d(20, 21)
    a.b_cond("ge", "cva_slow")

    # Fast pure-FMA degree-7 Estrin for phi1 only -> v22, v23; e = 1 - u*phi1 -> v18, v19
    a.fmul_2d(18, 16, 16); a.fmul_2d(19, 17, 17)  # u2
    a.fmul_2d(20, 18, 18); a.fmul_2d(21, 19, 19)  # u4
    _emit_estrin7_fma_4d(a, phi_base, 22, 23, 24, 25)
    a.mov_v(18, 13); a.mov_v(19, 13)
    a.fmls_2d(18, 16, 22); a.fmls_2d(19, 17, 23)

    a.label("cva_accum")
    a.ld1r_2d_post(20, 27)  # ee[j], x27 += 8
    a.fmul_2d(24, 14, 2); a.fmul_2d(25, 14, 3)    # dt * p
    a.fmul_2d(24, 24, 0); a.fmul_2d(25, 25, 1)    # lam * dt * p
    a.fmul_2d(24, 24, 22); a.fmul_2d(25, 25, 23)  # prot_j
    a.fmla_2d(4, 20, 24); a.fmla_2d(5, 20, 25)    # cva_acc += ee * prot_j
    a.fmul_2d(2, 2, 18); a.fmul_2d(3, 3, 19)      # p *= e

    a.subs_imm(11, 11, 1)
    a.b_cond("ne", "cva_j_loop")

    a.mov_reg(12, 13)
    a.add_imm(15, 15, 1)
    a.b("cva_pillar_loop")

    # Out-of-line cold paths for CVA loop
    a.label("cva_slow")
    a.fmin_2d(20, 18, 19); a.fminp_d(20, 20)
    a.fcmp_d(20, 21)
    a.b_cond("lt", "cva_mixed")

    a.fneg_2d(18, 16); a.fneg_2d(19, 17); a.bl("_exp_4d")
    a.fsub_2d(22, 13, 18); a.fdiv_2d(22, 22, 16)
    a.fsub_2d(23, 13, 19); a.fdiv_2d(23, 23, 17)
    a.b("cva_accum")

    a.label("cva_mixed")
    a.fmul_2d(18, 16, 16); a.fmul_2d(19, 17, 17)
    a.fmul_2d(20, 18, 18); a.fmul_2d(21, 19, 19)
    _emit_estrin7_fma_4d(a, phi_base, 6, 7, 24, 25)  # phi1_t -> v6, v7
    a.mov_v(8, 13); a.mov_v(9, 13)
    a.fmls_2d(8, 16, 6); a.fmls_2d(9, 17, 7)         # e_t -> v8, v9

    a.fneg_2d(18, 16); a.fneg_2d(19, 17); a.bl("_exp_4d")

    a.ldr_q(24, 28, a.coff("taylor_thresh"))
    a.fabs_2d(20, 16); a.fabs_2d(21, 17)
    a.fcmgt_2d(20, 24, 20); a.fcmgt_2d(21, 24, 21)
    a.mov_v(24, 20); a.bsl_v(24, 13, 16)
    a.mov_v(25, 21); a.bsl_v(25, 13, 17)
    a.fsub_2d(22, 13, 18); a.fdiv_2d(22, 22, 24)
    a.fsub_2d(23, 13, 19); a.fdiv_2d(23, 23, 25)
    a.bit_v(22, 6, 20); a.bit_v(23, 7, 21)
    a.bit_v(18, 8, 20); a.bit_v(19, 9, 21)
    a.b("cva_accum")

    a.label("cva_done")
    # cva = notl * lgd * cva_acc -> store at (3*M + 7)*N + i
    ldp_sp(6, 7, B_LGD)
    ldp_sp(8, 9, B_NOTL)
    a.fmul_2d(0, 4, 6); a.fmul_2d(1, 5, 7)
    a.fmul_2d(0, 0, 8); a.fmul_2d(1, 1, 9)
    a.add_reg(9, 24, 24); a.add_reg(9, 9, 24); a.add_imm(9, 9, 7)
    a.mul(9, 9, 19); a.add_reg(9, 9, 20)
    a.ldr_x(10, SP, S_OUT_DATA); a.add_reg(0, 10, 9, lsl=3)
    a.mov_reg(1, 21); a.bl("_store4_2d")

    # ------------------------------------------------------------------
    # Store target (5Y) & longest (10Y) outputs + JTD
    # Layout after hazard[M*N], survival[M*N]:
    #   2*M + 0: rpv01_target
    #   2*M + 1: prot_target
    #   2*M + 2: upfront_target
    #   2*M + 3: cs01_parallel
    #   2*M + 4: ir01_parallel
    #   2*M + 5: rec01
    #   2*M + 6: jtd
    #   2*M + 7 .. 3*M + 6: bucket_cs01[M]
    #   3*M + 7: cva (already stored!)
    #   3*M + 8: max_par_resid (already stored!)
    #   3*M + 9: upfront_10y
    #   3*M + 10: rpv01_10y
    # ------------------------------------------------------------------
    def store_out_slot(slot_from_2m: int) -> None:
        """Store v0, v1 to out[(2*M + slot_from_2m)*N + i]."""
        a.lsl_imm(9, 24, 1)
        a.add_imm(9, 9, slot_from_2m)
        a.mul(9, 9, 19)
        a.add_reg(9, 9, 20)
        a.ldr_x(10, SP, S_OUT_DATA)
        a.add_reg(0, 10, 9, lsl=3)
        a.mov_reg(1, 21)
        a.bl("_store4_2d")

    # Load rpv_c[target], prot_c[target]
    a.lsl_imm(10, 25, 5)
    a.add_sp_big(11, SP, B_RPV_C); a.add_reg(11, 11, 10); a.ldp_q(2, 3, 11, 0)   # rpv_t
    a.add_sp_big(11, SP, B_PROT_C); a.add_reg(11, 11, 10); a.ldp_q(4, 5, 11, 0)  # prot_unscaled_t
    ldp_sp(6, 7, B_LGD)
    ldp_sp(8, 9, B_CPN)
    ldp_sp(10, 11, B_NOTL)

    a.mov_v(0, 2); a.mov_v(1, 3); store_out_slot(0)  # rpv01_target
    a.fmul_2d(4, 4, 6); a.fmul_2d(5, 5, 7)           # prot_t = lgd * prot_c[target]
    a.mov_v(0, 4); a.mov_v(1, 5); store_out_slot(1)  # prot_target
    a.fmls_2d(4, 8, 2); a.fmls_2d(5, 9, 3)           # upf_t = prot_t - cpn * rpv_t
    stp_sp(4, 5, B_UPF_T)
    a.mov_v(0, 4); a.mov_v(1, 5); store_out_slot(2)  # upfront_target
    # jtd = notl * (lgd - upf_t)
    a.fsub_2d(0, 6, 4); a.fsub_2d(1, 7, 5)
    a.fmul_2d(0, 0, 10); a.fmul_2d(1, 1, 11)
    store_out_slot(6)  # jtd

    # 10Y (M - 1) upfront & rpv01
    a.sub_imm(10, 24, 1); a.lsl_imm(10, 10, 5)
    a.add_sp_big(11, SP, B_RPV_C); a.add_reg(11, 11, 10); a.ldp_q(2, 3, 11, 0)
    a.add_sp_big(11, SP, B_PROT_C); a.add_reg(11, 11, 10); a.ldp_q(4, 5, 11, 0)
    a.fmul_2d(4, 4, 6); a.fmul_2d(5, 5, 7)
    a.fmls_2d(4, 8, 2); a.fmls_2d(5, 9, 3)  # upf_10y
    a.mov_v(0, 4); a.mov_v(1, 5)
    a.add_reg(9, 24, 24); a.add_reg(9, 9, 24); a.add_imm(9, 9, 9)
    a.mul(9, 9, 19); a.add_reg(9, 9, 20)
    a.ldr_x(10, SP, S_OUT_DATA); a.add_reg(0, 10, 9, lsl=3)
    a.mov_reg(1, 21); a.bl("_store4_2d")    # upfront_10y
    a.mov_v(0, 2); a.mov_v(1, 3)
    a.add_reg(9, 24, 24); a.add_reg(9, 9, 24); a.add_imm(9, 9, 10)
    a.mul(9, 9, 19); a.add_reg(9, 9, 20)
    a.ldr_x(10, SP, S_OUT_DATA); a.add_reg(0, 10, 9, lsl=3)
    a.mov_reg(1, 21); a.bl("_store4_2d")    # rpv01_10y

    # Helper to reset bootstrap initial state to (p=1, prot=0, rpv=0, surv=1)
    def reset_boot_init() -> None:
        a.ldr_q(0, 28, a.coff("one")); a.mov_v(1, 0)
        stp_sp(0, 1, B_BOOT_PPREV)
        stp_sp(0, 1, B_BOOT_SURVPREV)
        a.movi_zero(0); a.movi_zero(1)
        stp_sp(0, 1, B_BOOT_PROTPREV)
        stp_sp(0, 1, B_BOOT_RPVPREV)

    # Helper to compute notl * ((lgd_vec * pb[target] - cpn * rb[target]) - upf_t) -> v0, v1
    def compute_bumped_diff(lgd_off: int) -> None:
        a.lsl_imm(10, 25, 5)
        a.add_sp_big(11, SP, B_PB); a.add_reg(11, 11, 10); a.ldp_q(0, 1, 11, 0)
        a.add_sp_big(11, SP, B_RB); a.add_reg(11, 11, 10); a.ldp_q(2, 3, 11, 0)
        ldp_sp(4, 5, lgd_off)
        ldp_sp(6, 7, B_CPN)
        ldp_sp(8, 9, B_UPF_T)
        ldp_sp(10, 11, B_NOTL)
        a.fmul_2d(0, 0, 4); a.fmul_2d(1, 1, 5)
        a.fmls_2d(0, 6, 2); a.fmls_2d(1, 7, 3)
        a.fsub_2d(0, 0, 8); a.fsub_2d(1, 1, 9)
        a.fmul_2d(0, 0, 10); a.fmul_2d(1, 1, 11)

    # ------------------------------------------------------------------
    # Parallel CS01 (+1 bp to pillars 0..target)
    # ------------------------------------------------------------------
    a.ldr_q(2, 28, a.coff("bp1"))
    a.add_sp_big(10, SP, B_S_CUR)
    a.add_sp_big(11, SP, B_S_BUMP)
    a.add_imm(12, 25, 1)  # target + 1
    a.label("bump_cs_loop")
    a.ldp_q(0, 1, 10, 0)
    a.fadd_2d(0, 0, 2); a.fadd_2d(1, 1, 2)
    a.stp_q(0, 1, 11, 0)
    a.add_imm(10, 10, 32); a.add_imm(11, 11, 32); a.sub_imm(12, 12, 1)
    a.cbnz(12, "bump_cs_loop")

    reset_boot_init()
    ldp_sp(0, 1, B_LGD); stp_sp(0, 1, B_BOOT_LGD)
    a.add_sp_big(0, SP, B_R_CUR)
    a.add_sp_big(1, SP, B_S_BUMP)
    a.movz(2, 0); a.add_imm(3, 25, 1)
    a.movz(4, 0); a.movz(5, 0)
    a.add_sp_big(6, SP, B_PB); a.add_sp_big(7, SP, B_RB); a.add_sp_big(8, SP, B_PCB)
    a.bl("_bootstrap_4d")
    a.cbnz(0, "compute_error")
    compute_bumped_diff(B_LGD)
    store_out_slot(3)  # cs01_parallel

    # ------------------------------------------------------------------
    # Parallel IR01 (+1 bp to forward rates 0..pend[target]-1)
    # ------------------------------------------------------------------
    a.ldr_x(12, SP, S_PEND_PTR)
    a.add_reg(12, 12, 25, lsl=3)
    a.ldr_x(12, 12, 0)  # pend[target]
    a.ldr_q(2, 28, a.coff("bp1"))
    a.add_sp_big(10, SP, B_R_CUR)
    a.add_sp_big(11, SP, B_R_BUMP)
    a.label("bump_ir_loop")
    a.ldp_q(0, 1, 10, 0)
    a.fadd_2d(0, 0, 2); a.fadd_2d(1, 1, 2)
    a.stp_q(0, 1, 11, 0)
    a.add_imm(10, 10, 32); a.add_imm(11, 11, 32); a.sub_imm(12, 12, 1)
    a.cbnz(12, "bump_ir_loop")

    reset_boot_init()
    ldp_sp(0, 1, B_LGD); stp_sp(0, 1, B_BOOT_LGD)
    a.add_sp_big(0, SP, B_R_BUMP)
    a.add_sp_big(1, SP, B_S_CUR)
    a.movz(2, 0); a.add_imm(3, 25, 1)
    a.movz(4, 0); a.movz(5, 0)
    a.add_sp_big(6, SP, B_PB); a.add_sp_big(7, SP, B_RB); a.add_sp_big(8, SP, B_PCB)
    a.bl("_bootstrap_4d")
    a.cbnz(0, "compute_error")
    compute_bumped_diff(B_LGD)
    store_out_slot(4)  # ir01_parallel

    # ------------------------------------------------------------------
    # Sticky-spread Recovery01 (+1% recovery -> lgd_b = 1 - (rec + 0.01))
    # ------------------------------------------------------------------
    ldp_sp(0, 1, B_REC)
    a.ldr_q(2, 28, a.coff("rec1"))
    a.ldr_q(3, 28, a.coff("one"))
    a.fadd_2d(0, 0, 2); a.fadd_2d(1, 1, 2)
    a.fsub_2d(0, 3, 0); a.fsub_2d(1, 3, 1)
    stp_sp(0, 1, B_LGD_B)
    stp_sp(0, 1, B_BOOT_LGD)

    reset_boot_init()
    a.add_sp_big(0, SP, B_R_CUR)
    a.add_sp_big(1, SP, B_S_CUR)
    a.movz(2, 0); a.add_imm(3, 25, 1)
    a.movz(4, 0); a.movz(5, 0)
    a.add_sp_big(6, SP, B_PB); a.add_sp_big(7, SP, B_RB); a.add_sp_big(8, SP, B_PCB)
    a.bl("_bootstrap_4d")
    a.cbnz(0, "compute_error")
    compute_bumped_diff(B_LGD_B)
    store_out_slot(5)  # rec01

    # ------------------------------------------------------------------
    # Bucketed CS01 (pillar k = 0..target; zero for k > target)
    # ------------------------------------------------------------------
    # First zero all M bucket slots for this batch
    a.movz(15, 0)
    a.label("zero_bcs_loop")
    a.cmp_reg(15, 24)
    a.b_cond("hs", "bcs_start")
    a.movi_zero(0); a.movi_zero(1)
    a.lsl_imm(9, 24, 1); a.add_imm(9, 9, 7); a.add_reg(9, 9, 15)
    a.mul(9, 9, 19); a.add_reg(9, 9, 20)
    a.ldr_x(10, SP, S_OUT_DATA); a.add_reg(0, 10, 9, lsl=3)
    a.mov_reg(1, 21); a.bl("_store4_2d")
    a.add_imm(15, 15, 1)
    a.b("zero_bcs_loop")

    a.label("bcs_start")
    ldp_sp(0, 1, B_LGD); stp_sp(0, 1, B_BOOT_LGD)
    a.movz(22, 0)  # x22 = k = 0..target (callee-preserved across _bootstrap_4d!)
    a.label("bcs_loop")
    a.cmp_reg(22, 25)
    a.b_cond("hi", "bcs_done")

    # Copy s_cur[k..target] into s_bump[k..target], bump s_bump[k] += 1e-4
    a.mov_reg(12, 22)
    a.label("bcs_copy_s")
    a.lsl_imm(10, 12, 5)
    a.add_sp_big(11, SP, B_S_CUR); a.add_reg(11, 11, 10); a.ldp_q(0, 1, 11, 0)
    a.cmp_reg(12, 22)
    a.b_cond("ne", "bcs_no_bump")
    a.ldr_q(2, 28, a.coff("bp1"))
    a.fadd_2d(0, 0, 2); a.fadd_2d(1, 1, 2)
    a.label("bcs_no_bump")
    a.add_sp_big(11, SP, B_S_BUMP); a.add_reg(11, 11, 10); a.stp_q(0, 1, 11, 0)
    a.add_imm(12, 12, 1)
    a.cmp_reg(12, 25)
    a.b_cond("ls", "bcs_copy_s")

    # Set initial prefix state: k == 0 -> (1, 0, 0, 1), else base prefix [k - 1]
    a.cbnz(22, "bcs_prefix_nonzero")
    reset_boot_init()
    a.b("bcs_do_boot")

    a.label("bcs_prefix_nonzero")
    a.sub_imm(10, 22, 1); a.lsl_imm(10, 10, 5)
    a.add_sp_big(11, SP, B_P_C); a.add_reg(11, 11, 10); a.ldp_q(0, 1, 11, 0); stp_sp(0, 1, B_BOOT_PPREV)
    a.add_sp_big(11, SP, B_PROT_C); a.add_reg(11, 11, 10); a.ldp_q(0, 1, 11, 0); stp_sp(0, 1, B_BOOT_PROTPREV)
    a.add_sp_big(11, SP, B_RPV_C); a.add_reg(11, 11, 10); a.ldp_q(0, 1, 11, 0); stp_sp(0, 1, B_BOOT_RPVPREV)
    a.add_sp_big(11, SP, B_SURV); a.add_reg(11, 11, 10); a.ldp_q(0, 1, 11, 0); stp_sp(0, 1, B_BOOT_SURVPREV)

    a.label("bcs_do_boot")
    a.add_sp_big(0, SP, B_R_CUR)
    a.add_sp_big(1, SP, B_S_BUMP)
    a.mov_reg(2, 22); a.add_imm(3, 25, 1)
    a.movz(4, 0); a.movz(5, 0)
    a.add_sp_big(6, SP, B_PB); a.add_sp_big(7, SP, B_RB); a.add_sp_big(8, SP, B_PCB)
    a.bl("_bootstrap_4d")
    a.cbnz(0, "compute_error")
    compute_bumped_diff(B_LGD)

    # Store at out[(2*M + 7 + k)*N + i]
    a.lsl_imm(9, 24, 1); a.add_imm(9, 9, 7); a.add_reg(9, 9, 22)
    a.mul(9, 9, 19); a.add_reg(9, 9, 20)
    a.ldr_x(10, SP, S_OUT_DATA); a.add_reg(0, 10, 9, lsl=3)
    a.mov_reg(1, 21); a.bl("_store4_2d")

    a.add_imm(22, 22, 1)
    a.b("bcs_loop")

    a.label("bcs_done")
    a.add_imm(20, 20, 4)
    a.b("batch_loop")

    # ==================================================================
    # 7B. DIRECT MATH PROBE MODE (flags == 1): _exp_2d & _ln_2d
    # ==================================================================
    a.label("run_math_probe")
    a.ldr_x(22, SP, S_IN_BUF); a.add_imm(22, 22, 64)           # exp_in
    a.add_reg(23, 22, 19, lsl=3)                               # ln_in
    a.ldr_x(24, SP, S_OUT_DATA)                                # exp_out
    a.add_reg(25, 24, 19, lsl=3)                               # ln_out
    a.movz(20, 0)

    a.label("probe_loop")
    a.cmp_reg(20, 19)
    a.b_cond("hs", "compute_done")
    a.sub_reg(21, 19, 20)
    a.cmp_imm(21, 4)
    a.b_cond("ls", "probe_rem_ok")
    a.movz(21, 4)
    a.label("probe_rem_ok")

    # exp_4d on 4 lanes
    a.add_reg(0, 22, 20, lsl=3); a.mov_reg(1, 21); a.bl("_load4_2d")
    a.mov_v(18, 0); a.mov_v(19, 1); a.bl("_exp_4d"); a.mov_v(0, 18); a.mov_v(1, 19)
    a.add_reg(0, 24, 20, lsl=3); a.mov_reg(1, 21); a.bl("_store4_2d")

    # ln_2d on 4 lanes
    a.add_reg(0, 23, 20, lsl=3); a.mov_reg(1, 21); a.bl("_load4_2d")
    a.mov_v(18, 0); a.bl("_ln_2d"); a.mov_v(0, 18)
    a.mov_v(18, 1); a.bl("_ln_2d"); a.mov_v(1, 18)
    a.add_reg(0, 25, 20, lsl=3); a.mov_reg(1, 21); a.bl("_store4_2d")

    a.add_imm(20, 20, 4)
    a.b("probe_loop")

    # ==================================================================
    # 8. Stop Timer, Output Finiteness Guard, ftruncate + write + close
    # ==================================================================
    a.label("compute_done")
    a.isb()
    a.mrs_cntvct(9)
    a.ldr_x(10, SP, S_T0)
    a.sub_reg(9, 9, 10)  # elapsed_ticks

    # Fill 64-byte output header
    a.ldr_x(11, SP, S_OUT_BUF)
    a.mov_imm64(12, CDS_OUTPUT_MAGIC); a.str_x(12, 11, 0)
    a.movz(12, CDS_ABI_VERSION);       a.str_x(12, 11, 8)
    a.ldr_x(12, SP, S_N);              a.str_x(12, 11, 16)
    a.ldr_x(12, SP, S_M);              a.str_x(12, 11, 24)
    a.ldr_x(12, SP, S_TARGET);         a.str_x(12, 11, 32)
    a.ldr_x(12, SP, S_FLAGS);          a.str_x(12, 11, 40)
    a.str_x(9, 11, 48)
    a.ldr_x(12, SP, S_FREQ);           a.str_x(12, 11, 56)

    # Hardening Rule #3: Post-compute finiteness check on EVERY output double
    a.ldr_x(0, SP, S_OUT_DATA)
    a.ldr_x(1, SP, S_N_OUT_DOUBLES)
    a.bl("_check_finite_arr")
    a.cbz(0, "out_finite_ok")
    a.movz(0, EXIT_NONFINITE_OUT)
    a.b("cleanup_exit")

    a.label("out_finite_ok")
    # Hardening Rule #1: ftruncate(out_fd, 0) ONLY now!
    a.ldr_x(0, SP, S_OUT_FD)
    a.movz(1, 0)
    a.movz(16, SYS_FTRUNCATE)
    a.svc()
    a.b_cond("cc", "ftrunc_ok")
    a.movz(0, EXIT_WRITE_OUT)
    a.b("cleanup_exit")

    a.label("ftrunc_ok")
    a.ldr_x(20, SP, S_OUT_BUF)
    a.ldr_x(21, SP, S_OUT_SIZE)
    a.label("write_loop")
    a.cbz(21, "write_done")
    a.ldr_x(0, SP, S_OUT_FD)
    a.mov_reg(1, 20)
    a.mov_reg(2, 21)
    a.movz(16, SYS_WRITE)
    a.svc()
    a.b_cond("cc", "write_ok")
    a.cmp_imm(0, EINTR)
    a.b_cond("eq", "write_loop")
    a.movz(0, EXIT_WRITE_OUT)
    a.b("cleanup_exit")
    a.label("write_ok")
    a.cbnz(0, "write_adv")
    a.movz(0, EXIT_WRITE_OUT)
    a.b("cleanup_exit")
    a.label("write_adv")
    a.add_reg(20, 20, 0)
    a.sub_reg(21, 21, 0)
    a.b("write_loop")

    a.label("write_done")
    # Check SYS_close return codes!
    a.ldr_x(0, SP, S_OUT_BUF)
    a.ldr_x(1, SP, S_OUT_MAPLEN)
    a.movz(16, SYS_MUNMAP)
    a.svc()
    a.ldr_x(0, SP, S_IN_BUF)
    a.ldr_x(1, SP, S_IN_MAPLEN)
    a.movz(16, SYS_MUNMAP)
    a.svc()

    a.ldr_x(0, SP, S_OUT_FD)
    a.movz(16, SYS_CLOSE)
    a.svc()
    a.b_cond("cs", "err_close")
    a.ldr_x(0, SP, S_IN_FD)
    a.movz(16, SYS_CLOSE)
    a.svc()
    a.b_cond("cs", "err_close")
    a.movz(0, EXIT_OK)
    a.b("exit_now")

    # --- Error landing pads ---
    a.label("err_bad_header");   a.movz(0, EXIT_BAD_HEADER);   a.b("cleanup_exit")
    a.label("err_bad_size");     a.movz(0, EXIT_BAD_SIZE);     a.b("cleanup_exit")
    a.label("err_bad_domain");   a.movz(0, EXIT_BAD_DOMAIN);   a.b("cleanup_exit")
    a.label("err_nonfinite_in"); a.movz(0, EXIT_NONFINITE_IN); a.b("cleanup_exit")
    a.label("err_close");        a.movz(0, EXIT_CLOSE);        a.b("exit_now")
    a.label("compute_error")  # rc already in x0!

    a.label("cleanup_exit")
    a.mov_reg(19, 0)  # preserve exit code
    a.ldr_x(0, SP, S_OUT_BUF); a.cbz(0, "cl_inbuf")
    a.ldr_x(1, SP, S_OUT_MAPLEN); a.movz(16, SYS_MUNMAP); a.svc()
    a.label("cl_inbuf")
    a.ldr_x(0, SP, S_IN_BUF); a.cbz(0, "cl_outfd")
    a.ldr_x(1, SP, S_IN_MAPLEN); a.movz(16, SYS_MUNMAP); a.svc()
    a.label("cl_outfd")
    a.ldr_x(0, SP, S_OUT_FD); a.cmp_imm(0, 0); a.b_cond("lt", "cl_infd")
    a.movz(16, SYS_CLOSE); a.svc()
    a.label("cl_infd")
    a.ldr_x(0, SP, S_IN_FD); a.cmp_imm(0, 0); a.b_cond("lt", "cl_done")
    a.movz(16, SYS_CLOSE); a.svc()
    a.label("cl_done")
    a.mov_reg(0, 19)

    a.label("exit_now")
    a.movz(16, SYS_EXIT)
    a.svc()

    # ==================================================================
    # SUBROUTINE: _check_finite_arr(x0=ptr, x1=count) -> x0 (0=ok, 1=bad)
    # Checks IEEE-754 exponent ((bits >> 52) & 0x7FF) != 0x7FF
    # ==================================================================
    a.label("_check_finite_arr")
    a.mov_imm64(2, 0x7FF0000000000000)
    a.label("cfa_loop")
    a.cbz(1, "cfa_ok")
    a.ldr_x(3, 0, 0)
    a.and_reg(3, 3, 2)
    a.cmp_reg(3, 2)
    a.b_cond("eq", "cfa_bad")
    a.add_imm(0, 0, 8)
    a.sub_imm(1, 1, 1)
    a.b("cfa_loop")
    a.label("cfa_ok")
    a.movz(0, 0)
    a.ret()
    a.label("cfa_bad")
    a.movz(0, 1)
    a.ret()

    # ==================================================================
    # SUBROUTINE: _load4_2d(x0=ptr, x1=rem in 1..4) -> v0, v1
    # Fast path rem==4 is a single LDP Q0, Q1, [x0]!
    # Tail rem<4 pads missing lanes with lane 0.
    # ==================================================================
    a.label("_load4_2d")
    a.cmp_imm(1, 4)
    a.b_cond("ne", "l4_tail")
    a.ldp_q(0, 1, 0, 0)
    a.ret()
    a.label("l4_tail")
    a.ld1r_2d(0, 0)
    a.mov_v(1, 0)
    a.cmp_imm(1, 1)
    a.b_cond("eq", "l4_ret")
    a.ldr_x(2, 0, 8); a.ins_d_gpr(0, 1, 2)
    a.cmp_imm(1, 2)
    a.b_cond("eq", "l4_ret")
    a.ldr_x(2, 0, 16); a.ins_d_gpr(1, 0, 2)
    a.label("l4_ret")
    a.ret()

    # ==================================================================
    # SUBROUTINE: _store4_2d(x0=ptr, x1=rem in 1..4, v0, v1)
    # ==================================================================
    a.label("_store4_2d")
    a.cmp_imm(1, 4)
    a.b_cond("ne", "s4_tail")
    a.stp_q(0, 1, 0, 0)
    a.ret()
    a.label("s4_tail")
    a.str_d(0, 0, 0)
    a.cmp_imm(1, 1)
    a.b_cond("eq", "s4_ret")
    a.umov_x_d(2, 0, 1); a.str_x(2, 0, 8)
    a.cmp_imm(1, 2)
    a.b_cond("eq", "s4_ret")
    a.str_d(1, 0, 16)
    a.label("s4_ret")
    a.ret()

    # ==================================================================
    # SUBROUTINE: _exp_4d (v18, v19 in/out; ZERO stack spills; preserves v0..v17, all GPRs)
    # Dual-bank interleaved Cody-Waite + degree-13 Estrin + split-k scaling
    # (<= 1.0 ULP on [-745.13, +709.7827]; natural +Inf overflow for x > ln(DBL_MAX))
    # ==================================================================
    a.label("_exp_4d")
    a.ldr_q(20, 28, a.coff("exp_clamp_lo"))
    a.ldr_q(21, 28, a.coff("exp_ovf_clamp"))
    a.fmin_2d(18, 18, 21); a.fmin_2d(19, 19, 21)
    a.fmax_2d(18, 18, 20); a.fmax_2d(19, 19, 20)

    a.ldr_q(20, 28, a.coff("inv_ln2"))
    a.fmul_2d(22, 18, 20); a.fmul_2d(23, 19, 20)
    a.frintn_2d(22, 22);   a.frintn_2d(23, 23)     # kf_A, kf_B
    a.fcvtns_2d(24, 22);   a.fcvtns_2d(25, 23)     # k_A, k_B

    a.ldr_q(20, 28, a.coff("ln2_hi"))
    a.ldr_q(21, 28, a.coff("ln2_lo"))
    a.fmls_2d(18, 22, 20); a.fmls_2d(19, 23, 20)
    a.fmls_2d(18, 22, 21); a.fmls_2d(19, 23, 21)   # r_A, r_B

    a.fmul_2d(20, 18, 18); a.fmul_2d(21, 19, 19)   # r2_A, r2_B
    a.fmul_2d(22, 20, 20); a.fmul_2d(23, 21, 21)   # r4_A, r4_B

    # w1 = (c8 + r*c9) + r2*(c10 + r*c11) + r4*(c12 + r*c13) -> v26, v27 (LDP Q pairs!)
    a.ldp_q(26, 29, 28, exp_poly_base + 10 * 16)   # c12, c13
    a.mov_v(27, 26)
    a.fmla_2d(26, 18, 29); a.fmla_2d(27, 19, 29)
    a.fmul_2d(26, 26, 22); a.fmul_2d(27, 27, 23)   # r4 * pCD

    a.ldp_q(30, 29, 28, exp_poly_base + 8 * 16)    # c10, c11
    a.mov_v(31, 30)
    a.fmla_2d(30, 18, 29); a.fmla_2d(31, 19, 29)
    a.fmla_2d(26, 20, 30); a.fmla_2d(27, 21, 31)   # r2*pAB + r4*pCD

    a.ldp_q(28, 29, 28, exp_poly_base + 6 * 16)    # c8, c9
    a.fadd_2d(26, 26, 28); a.fadd_2d(27, 27, 28)
    a.fmla_2d(26, 18, 29); a.fmla_2d(27, 19, 29)   # w1

    # q1 + r4*w1
    a.fmul_2d(26, 26, 22); a.fmul_2d(27, 27, 23)
    a.ldp_q(30, 29, 28, exp_poly_base + 4 * 16)    # c6, c7
    a.mov_v(31, 30)
    a.fmla_2d(30, 18, 29); a.fmla_2d(31, 19, 29)
    a.fmla_2d(26, 20, 30); a.fmla_2d(27, 21, 31)

    a.ldp_q(28, 29, 28, exp_poly_base + 2 * 16)    # c4, c5
    a.fadd_2d(26, 26, 28); a.fadd_2d(27, 27, 28)
    a.fmla_2d(26, 18, 29); a.fmla_2d(27, 19, 29)

    # poly = 1 + r + r2*(c2 + r*c3) + r4*(q1 + r4*w1)
    a.fmul_2d(26, 26, 22); a.fmul_2d(27, 27, 23)
    a.ldp_q(30, 29, 28, exp_poly_base + 0 * 16)    # c2, c3
    a.mov_v(31, 30)
    a.fmla_2d(30, 18, 29); a.fmla_2d(31, 19, 29)
    a.fmla_2d(26, 20, 30); a.fmla_2d(27, 21, 31)

    a.ldr_q(28, 28, a.coff("one"))
    a.fadd_2d(18, 28, 18); a.fadd_2d(19, 28, 19)
    a.fadd_2d(26, 18, 26); a.fadd_2d(27, 19, 27)

    # Split-k scaling: k1 = k >> 1, k2 = k - k1 (k in v24, v25)
    a.ldr_q(28, 28, a.coff("exp_bias"))
    a.sshr_2d(20, 24, 1);  a.sshr_2d(21, 25, 1)
    a.sub_2d(22, 24, 20);  a.sub_2d(23, 25, 21)
    a.add_2d(20, 20, 28);  a.add_2d(21, 21, 28)
    a.shl_2d(20, 20, 52);  a.shl_2d(21, 21, 52)
    a.add_2d(22, 22, 28);  a.add_2d(23, 23, 28)
    a.shl_2d(22, 22, 52);  a.shl_2d(23, 23, 52)
    a.fmul_2d(18, 26, 20); a.fmul_2d(19, 27, 21)
    a.fmul_2d(18, 18, 22); a.fmul_2d(19, 19, 23)
    a.ret()

    # ==================================================================
    # SUBROUTINE: _ln_2d (v18 in/out; clobbers ONLY v20..v31; preserves v0..v17, v19, all GPRs)
    # Branchless 2^54 subnormal-safe normalization (handles 5e-324 .. 1.797e308, <= 2 ULP)
    # ==================================================================
    a.label("_ln_2d")
    a.ldr_q(20, 28, a.coff("min_norm_bits"))
    a.ldr_q(21, 28, a.coff("two54"))
    a.ldr_q(22, 28, a.coff("one"))
    # is_sub = (x < min_norm) = fcmgt(min_norm, x) -> v23
    a.fcmgt_2d(23, 20, 18)
    a.mov_v(24, 23); a.bsl_v(24, 21, 22)  # mult = is_sub ? 2^54 : 1.0
    a.fmul_2d(18, 18, 24)                 # xs (guaranteed normal!)

    a.ldr_q(25, 28, a.coff("bias_sub"))
    a.ldr_q(26, 28, a.coff("exp_bias"))
    a.mov_v(24, 23); a.bsl_v(24, 25, 26)  # bias = is_sub ? 1077 : 1023

    # e_int = (u >> 52) - bias -> v25
    a.ushr_2d(25, 18, 52)
    a.sub_2d(25, 25, 24)
    # m = (u & mant_mask) | one_bits -> v18
    a.ldr_q(26, 28, a.coff("mant_mask"))
    a.ldr_q(27, 28, a.coff("one_bits"))
    a.and_v(18, 18, 26)
    a.orr_v(18, 18, 27)

    # Normalize m into [sqrt(0.5), sqrt(2)]: ge = (m >= sqrt2) -> v23
    a.ldr_q(26, 28, a.coff("sqrt2"))
    a.ldr_q(27, 28, a.coff("half"))
    a.fcmge_2d(23, 18, 26)
    a.fmul_2d(24, 18, 27)
    a.bit_v(18, 24, 23)     # m = ge ? m*0.5 : m
    a.sub_2d(25, 25, 23)    # e_int -= ge (ge == -1 -> +1)

    # t = (m - 1) / (m + 1) -> v18; s = t^2 -> v20, s2 -> v21, s4 -> v23, s8 -> v24
    a.fsub_2d(26, 18, 22)
    a.fadd_2d(27, 18, 22)
    a.fdiv_2d(18, 26, 27)   # t
    a.fmul_2d(20, 18, 18)   # s
    a.fmul_2d(21, 20, 20)   # s2
    a.fmul_2d(23, 21, 21)   # s4
    a.fmul_2d(24, 23, 23)   # s8

    # Compute ln(m) = 2*t + (2*t*s) * q(s), where q(s) = 1/3 + s/5 + ... + s^8/19
    # Keeping the leading 2*t separate eliminates repeated rounding against 1.0 (<= 2.0 ULP everywhere!)
    a.ldr_q(26, 28, a.coff("ln_c1")); a.ldr_q(27, 28, a.coff("ln_c2")); a.fmla_2d(26, 20, 27)
    a.ldr_q(28, 28, a.coff("ln_c3")); a.ldr_q(29, 28, a.coff("ln_c4")); a.fmla_2d(28, 20, 29)
    a.fmla_2d(26, 21, 28)   # p0 -> v26

    a.ldr_q(28, 28, a.coff("ln_c5")); a.ldr_q(29, 28, a.coff("ln_c6")); a.fmla_2d(28, 20, 29)
    a.ldr_q(30, 28, a.coff("ln_c7")); a.ldr_q(31, 28, a.coff("ln_c8")); a.fmla_2d(30, 20, 31)
    a.fmla_2d(28, 21, 30)   # p1 -> v28
    a.fmla_2d(26, 23, 28)   # p0 + s4*p1 -> v26

    a.ldr_q(28, 28, a.coff("ln_c9"))
    a.fmla_2d(26, 24, 28)   # q(s) -> v26

    a.fadd_2d(18, 18, 18)   # 2*t -> v18
    a.fmul_2d(20, 18, 20)   # 2*t*s -> v20
    a.fmla_2d(18, 20, 26)   # ln_m = 2*t + (2*t*s)*q(s) -> v18

    a.scvtf_2d(25, 25)      # ef
    a.ldr_q(26, 28, a.coff("ln2_lo"))
    a.ldr_q(27, 28, a.coff("ln2_hi"))
    a.fmla_2d(18, 25, 26)
    a.fmla_2d(18, 25, 27)
    a.ret()

    # ==================================================================
    # SUBROUTINE: _eval_pillar_4d (ZERO STACK SPILLS INSIDE HOT LOOP!)
    # Inputs:
    #   x0 = &r_vec[j0] (32-byte stride per interval)
    #   x1 = &dt_arr[j0]
    #   x2 = &acc_arr[j0]
    #   x3 = &pdt_arr[j0]
    #   x4 = count = j1 - j0 (>= 1)
    #   v0, v1 = lam_A, lam_B
    #   v2, v3 = p_start_A, p_start_B
    # Outputs:
    #   v4, v5   = prot_A, prot_B
    #   v6, v7   = dprot_A, dprot_B
    #   v8, v9   = rpv_A, rpv_B
    #   v10, v11 = drpv_A, drpv_B
    #   v2, v3   = p_end_A, p_end_B
    # Preserves: v0, v1, x19..x28, sp. (Saves ONLY LR on entry if calling _exp_2d!)
    # ==================================================================
    a.label("_eval_pillar_4d")
    a.stp_x_pre(LR, 29, SP, -16)  # 16-byte stack frame for LR only (ZERO spills inside loop!)
    a.movi_zero(4); a.movi_zero(5)
    a.movi_zero(6); a.movi_zero(7)
    a.movi_zero(8); a.movi_zero(9)
    a.movi_zero(10); a.movi_zero(11)
    a.movi_zero(12)                # tau = 0.0
    a.ldr_q(13, 28, a.coff("one")) # one = 1.0

    a.label("ep4_loop")
    a.ld1r_2d_post(14, 1)          # dt, x1 += 8
    a.ldp_q_post(16, 17, 0, 32)    # r_A, r_B, x0 += 32 (single 32B post-index load!)
    a.fadd_2d(16, 16, 0); a.fadd_2d(17, 17, 1)
    a.fmul_2d(16, 16, 14); a.fmul_2d(17, 17, 14)  # u_A, u_B

    # Fast check: max(|u_A|, |u_B|) < 0.05 (straight-line fallthrough on 92.8% of intervals)
    a.fabs_2d(18, 16); a.fabs_2d(19, 17)
    a.fmax_2d(20, 18, 19); a.fmaxp_d(20, 20)
    a.ldr_d(21, 28, a.coff("taylor_thresh"))
    a.fcmp_d(20, 21)
    a.b_cond("ge", "ep4_slow")

    # --- FAST PATH: Interleaved Dual-Bank Pure-FMA Estrin (ZERO spills, ZERO taken branches!) ---
    a.fmul_2d(18, 16, 16); a.fmul_2d(19, 17, 17)  # u2_A, u2_B
    a.fmul_2d(20, 18, 18); a.fmul_2d(21, 19, 19)  # u4_A, u4_B
    _emit_estrin7_fma_4d(a, phi_base, 22, 23, 24, 25)   # phi1_A, phi1_B
    _emit_estrin6_fma_4d(a, psi_base, 24, 25, 26, 27)   # psi_A, psi_B
    _emit_estrin4_fma_4d(a, chi_base, 26, 27)           # chi_A, chi_B
    a.mov_v(18, 13); a.mov_v(19, 13)
    a.fmls_2d(18, 16, 22); a.fmls_2d(19, 17, 23)

    # --- FUSED DUAL-BANK LEG & DERIVATIVE ACCUMULATION (STRAIGHT-LINE FALLTHROUGH!) ---
    a.label("ep4_accum")
    a.fmul_2d(20, 14, 2); a.fmul_2d(21, 14, 3)
    a.fmul_2d(2, 2, 18);  a.fmul_2d(3, 3, 19)
    a.fmul_2d(28, 0, 20); a.fmul_2d(29, 1, 21)

    a.fmla_2d(4, 28, 22); a.fmla_2d(5, 29, 23)

    a.fmls_2d(20, 28, 12); a.fmls_2d(21, 29, 12)
    a.fmul_2d(30, 28, 14); a.fmul_2d(31, 29, 14)

    a.fmul_2d(18, 30, 24); a.fmul_2d(19, 31, 25)
    a.fmla_2d(6, 20, 22);  a.fmla_2d(7, 21, 23)
    a.fsub_2d(6, 6, 18);   a.fsub_2d(7, 7, 19)

    a.ld1r_2d_post(15, 3)  # pdt, x3 += 8
    a.fmul_2d(16, 15, 2);  a.fmul_2d(17, 15, 3)
    a.fadd_2d(12, 12, 14)
    a.fadd_2d(8, 8, 16);   a.fadd_2d(9, 9, 17)
    a.fmls_2d(10, 12, 16); a.fmls_2d(11, 12, 17)

    # Check scalar acc[j] == 0 (straight-line fallthrough on 40/41 = 97.6% of intervals)
    a.ldr_x_post(9, 2, 8)
    a.cbnz(9, "ep4_acc_nz")

    # Fast acc == 0 path: straight-line into fused subs + b.ne back-edge (1-branch loop!)
    a.fadd_2d(8, 8, 18);   a.fadd_2d(9, 9, 19)
    a.fmul_2d(20, 20, 14); a.fmul_2d(21, 21, 14)
    a.fmul_2d(30, 30, 14); a.fmul_2d(31, 31, 14)
    a.fmla_2d(10, 20, 24); a.fmla_2d(11, 21, 25)
    a.fmls_2d(10, 30, 26); a.fmls_2d(11, 31, 27)

    a.label("ep4_next")
    a.subs_imm(4, 4, 1)
    a.b_cond("ne", "ep4_loop")

    a.ldp_x_post(LR, 29, SP, 16)
    a.ret()

    # --- OUT-OF-LINE COLD BLOCKS FOR _eval_pillar_4d ---
    a.label("ep4_acc_nz")
    a.dup_2d_gpr(15, 9)
    a.fmul_2d(22, 15, 22); a.fmul_2d(23, 15, 23)
    a.fmla_2d(22, 14, 24); a.fmla_2d(23, 14, 25)
    a.fmul_2d(24, 15, 24); a.fmul_2d(25, 15, 25)
    a.fmla_2d(24, 14, 26); a.fmla_2d(25, 14, 27)
    a.fmla_2d(8, 28, 22);  a.fmla_2d(9, 29, 23)
    a.fmla_2d(10, 20, 22); a.fmla_2d(11, 21, 23)
    a.fmls_2d(10, 30, 24); a.fmls_2d(11, 31, 25)
    a.b("ep4_next")

    a.label("ep4_slow")
    a.fmin_2d(20, 18, 19); a.fminp_d(20, 20)
    a.fcmp_d(20, 21)
    a.b_cond("lt", "ep4_mixed")

    a.fneg_2d(18, 16); a.fneg_2d(19, 17); a.bl("_exp_4d")
    a.fdiv_2d(28, 13, 16); a.fdiv_2d(29, 13, 17)
    a.fsub_2d(22, 13, 18); a.fsub_2d(23, 13, 19)
    a.fmul_2d(22, 22, 28); a.fmul_2d(23, 23, 29)
    a.fsub_2d(24, 22, 18); a.fsub_2d(25, 23, 19)
    a.fmul_2d(24, 24, 28); a.fmul_2d(25, 25, 29)
    a.fadd_2d(26, 24, 24); a.fadd_2d(27, 25, 25)
    a.fsub_2d(26, 26, 18); a.fsub_2d(27, 27, 19)
    a.fmul_2d(26, 26, 28); a.fmul_2d(27, 27, 29)
    a.b("ep4_accum")

    a.label("ep4_mixed")
    a.sub_imm(SP, SP, 128)
    a.fmul_2d(18, 16, 16); a.fmul_2d(19, 17, 17)
    a.fmul_2d(20, 18, 18); a.fmul_2d(21, 19, 19)
    _emit_estrin7_fma_4d(a, phi_base, 22, 23, 24, 25); a.stp_q(22, 23, SP, 0)
    _emit_estrin7_fma_4d(a, psi_base, 24, 25, 26, 27); a.stp_q(24, 25, SP, 32)
    _emit_estrin7_4d(a, chi_base, 26, 27); a.stp_q(26, 27, SP, 64)
    a.mov_v(18, 13); a.mov_v(19, 13)
    a.fmls_2d(18, 16, 22); a.fmls_2d(19, 17, 23)
    a.stp_q(18, 19, SP, 96)

    a.fneg_2d(18, 16); a.fneg_2d(19, 17); a.bl("_exp_4d")

    a.ldr_q(28, 28, a.coff("taylor_thresh"))
    a.fabs_2d(20, 16); a.fabs_2d(21, 17)
    a.fcmgt_2d(20, 28, 20); a.fcmgt_2d(21, 28, 21)

    a.mov_v(28, 20); a.bsl_v(28, 13, 16); a.fdiv_2d(28, 13, 28)
    a.mov_v(29, 21); a.bsl_v(29, 13, 17); a.fdiv_2d(29, 13, 29)

    a.fsub_2d(22, 13, 18); a.fsub_2d(23, 13, 19)
    a.fmul_2d(22, 22, 28); a.fmul_2d(23, 23, 29)
    a.fsub_2d(24, 22, 18); a.fsub_2d(25, 23, 19)
    a.fmul_2d(24, 24, 28); a.fmul_2d(25, 25, 29)
    a.fadd_2d(26, 24, 24); a.fadd_2d(27, 25, 25)
    a.fsub_2d(26, 26, 18); a.fsub_2d(27, 27, 19)
    a.fmul_2d(26, 26, 28); a.fmul_2d(27, 27, 29)

    a.ldp_q(28, 29, SP, 0);  a.bit_v(22, 28, 20); a.bit_v(23, 29, 21)
    a.ldp_q(28, 29, SP, 32); a.bit_v(24, 28, 20); a.bit_v(25, 29, 21)
    a.ldp_q(28, 29, SP, 64); a.bit_v(26, 28, 20); a.bit_v(27, 29, 21)
    a.ldp_q(28, 29, SP, 96); a.bit_v(18, 28, 20); a.bit_v(19, 29, 21)
    a.add_imm(SP, SP, 128)
    a.b("ep4_accum")

    # ==================================================================
    # SUBROUTINE: _eval_pillar_f0_4d (lam == 0 exact discount-only rpv01)
    # Matched directly by eval_pillar_f0_4d in c/cds_simd.c.
    # Inputs: x0=&r[j0], x1=&dt[j0], x3=&pdt[j0], x4=count, v2,v3=p_start
    # Outputs: v8, v9 = rpv01(lam=0)
    # ==================================================================
    a.label("_eval_pillar_f0_4d")
    a.stp_x_pre(LR, 29, SP, -16)
    a.movi_zero(8); a.movi_zero(9)
    a.ldr_q(13, 28, a.coff("one"))

    a.label("f0_loop")
    a.ld1r_2d_post(14, 1)
    a.ldp_q_post(16, 17, 0, 32)
    a.fmul_2d(16, 16, 14); a.fmul_2d(17, 17, 14)  # u = r * dt
    a.fabs_2d(18, 16); a.fabs_2d(19, 17)
    a.fmax_2d(20, 18, 19); a.fmaxp_d(20, 20)
    a.ldr_d(21, 28, a.coff("taylor_thresh"))
    a.fcmp_d(20, 21)
    a.b_cond("ge", "f0_exp")

    a.fmul_2d(18, 16, 16); a.fmul_2d(19, 17, 17)
    a.fmul_2d(20, 18, 18); a.fmul_2d(21, 19, 19)
    _emit_estrin7_fma_4d(a, phi_base, 22, 23, 24, 25)
    a.mov_v(18, 13); a.mov_v(19, 13)
    a.fmls_2d(18, 16, 22); a.fmls_2d(19, 17, 23)

    a.label("f0_accum")
    a.ld1r_2d_post(15, 3)
    a.fmul_2d(2, 2, 18); a.fmul_2d(3, 3, 19)
    a.fmla_2d(8, 15, 2); a.fmla_2d(9, 15, 3)
    a.subs_imm(4, 4, 1)
    a.b_cond("ne", "f0_loop")

    a.ldp_x_post(LR, 29, SP, 16)
    a.ret()

    a.label("f0_exp")
    a.fneg_2d(18, 16); a.fneg_2d(19, 17); a.bl("_exp_4d")
    a.b("f0_accum")

    # ==================================================================
    # SUBROUTINE: _eval_pillar_val_4d (value-only prot & rpv for lam=MAX_HAZARD)
    # Matched directly by eval_pillar_val_4d in c/cds_simd.c.
    # Inputs: x0=&r[j0], x1=&dt[j0], x2=&acc[j0], x3=&pdt[j0], x4=count, v0,v1=lam, v2,v3=p_start
    # Outputs: v4,v5 = prot, v8,v9 = rpv
    # ==================================================================
    a.label("_eval_pillar_val_4d")
    a.stp_x_pre(LR, 29, SP, -16)
    a.movi_zero(4); a.movi_zero(5)
    a.movi_zero(8); a.movi_zero(9)
    a.ldr_q(13, 28, a.coff("one"))

    a.label("val_loop")
    a.ld1r_2d_post(14, 1)
    a.ldp_q_post(16, 17, 0, 32)
    a.fadd_2d(16, 16, 0); a.fadd_2d(17, 17, 1)
    a.fmul_2d(16, 16, 14); a.fmul_2d(17, 17, 14)

    a.fabs_2d(18, 16); a.fabs_2d(19, 17)
    a.fmin_2d(20, 18, 19); a.fminp_d(20, 20)
    a.ldr_d(21, 28, a.coff("taylor_thresh"))
    a.fcmp_d(20, 21)
    a.b_cond("lt", "val_small_or_mix")

    # All 4 lanes >= 0.05 (100% of MAX_HAZARD intervals!) -> straight-line!
    a.fneg_2d(18, 16); a.fneg_2d(19, 17); a.bl("_exp_4d")
    a.fdiv_2d(28, 13, 16); a.fdiv_2d(29, 13, 17)
    a.fsub_2d(22, 13, 18); a.fsub_2d(23, 13, 19)
    a.fmul_2d(22, 22, 28); a.fmul_2d(23, 23, 29)  # phi1
    a.fsub_2d(24, 22, 18); a.fsub_2d(25, 23, 19)
    a.fmul_2d(24, 24, 28); a.fmul_2d(25, 25, 29)  # psi

    a.label("val_accum")
    a.fmul_2d(20, 14, 2); a.fmul_2d(21, 14, 3)    # dt * p
    a.fmul_2d(2, 2, 18);  a.fmul_2d(3, 3, 19)     # p = p * e
    a.fmul_2d(28, 0, 20); a.fmul_2d(29, 1, 21)    # ld_p
    a.fmla_2d(4, 28, 22); a.fmla_2d(5, 29, 23)    # prot += ld_p * phi1

    a.ld1r_2d_post(15, 3)                          # pdt
    a.fmla_2d(8, 15, 2);  a.fmla_2d(9, 15, 3)     # rpv += pdt * p1

    a.ld1r_2d_post(15, 2)                          # acc
    a.fmul_2d(22, 15, 22); a.fmul_2d(23, 15, 23)
    a.fmla_2d(22, 14, 24); a.fmla_2d(23, 14, 25)
    a.fmla_2d(8, 28, 22);  a.fmla_2d(9, 29, 23)   # rpv += ld_p * (acc*phi1 + dt*psi)

    a.subs_imm(4, 4, 1)
    a.b_cond("ne", "val_loop")

    a.ldp_x_post(LR, 29, SP, 16)
    a.ret()

    a.label("val_small_or_mix")
    a.fmul_2d(18, 16, 16); a.fmul_2d(19, 17, 17)
    a.fmul_2d(20, 18, 18); a.fmul_2d(21, 19, 19)
    _emit_estrin7_fma_4d(a, phi_base, 22, 23, 24, 25)
    _emit_estrin6_fma_4d(a, psi_base, 24, 25, 26, 27)
    a.mov_v(18, 13); a.mov_v(19, 13)
    a.fmls_2d(18, 16, 22); a.fmls_2d(19, 17, 23)
    a.b("val_accum")

    # ==================================================================
    # SUBROUTINE: _bootstrap_4d
    # Args:
    #   x0=r_base, x1=s_base, x2=start_p, x3=end_p,
    #   x4=lam_out (or 0), x5=surv_out (or 0), x6=prot_out, x7=rpv_out, x8=p_out
    # Uses caller SP frame (saved in x15? Wait: push callee regs -> use x29 = caller_sp!)
    # Returns x0 = EXIT_OK / EXIT_NEG_HAZARD / EXIT_NO_CONVERGE
    # Preserves x19..x28, SP!
    # ==================================================================
    a.label("_bootstrap_4d")
    # Save x19..x27, LR, FP + 5 hoisted pillar-slice arg slots (144 bytes -> caller SP = x29 = SP + 144!)
    a.stp_x_pre(29, LR, SP, -144)
    a.str_x(19, SP, 16); a.str_x(20, SP, 24)
    a.str_x(21, SP, 32); a.str_x(22, SP, 40)
    a.str_x(23, SP, 48); a.str_x(24, SP, 56)
    a.str_x(25, SP, 64); a.str_x(26, SP, 72)
    a.str_x(27, SP, 80)
    a.add_imm(29, SP, 144)  # x29 = caller's SP!

    # Assign callee-saved regs inside _bootstrap_4d:
    #   x19=r_base, x20=s_base, x21=k, x22=end_p
    #   x23=lam_out, x24=surv_out, x25=prot_out, x26=rpv_out, x27=p_out
    a.mov_reg(19, 0); a.mov_reg(20, 1)
    a.mov_reg(21, 2); a.mov_reg(22, 3)
    a.mov_reg(23, 4); a.mov_reg(24, 5)
    a.mov_reg(25, 6); a.mov_reg(26, 7)
    a.mov_reg(27, 8)

    def ldp_csp(vt1: int, vt2: int, off: int, tmp: int = 9) -> None:
        if off <= 1008:
            a.ldp_q(vt1, vt2, 29, off)
        else:
            a.add_sp_big(tmp, 29, off)
            a.ldp_q(vt1, vt2, tmp, 0)

    def stp_csp(vt1: int, vt2: int, off: int, tmp: int = 9) -> None:
        if off <= 1008:
            a.stp_q(vt1, vt2, 29, off)
        else:
            a.add_sp_big(tmp, 29, off)
            a.stp_q(vt1, vt2, tmp, 0)

    def prep_ep4_args() -> None:
        """Reload hoisted pillar slice args (x0..x4) from [sp, #96..128]."""
        a.ldr_x(0, SP, 96)
        a.ldr_x(1, SP, 104)
        a.ldr_x(2, SP, 112)
        a.ldr_x(3, SP, 120)
        a.ldr_x(4, SP, 128)

    a.label("boot_k_loop")
    a.cmp_reg(21, 22)
    a.b_cond("hs", "boot_ok")

    # Hoist pillar slice pointers (x0..x4) ONCE per pillar k into [sp, #96..128]
    a.ldr_x(12, 29, S_PEND_PTR)
    a.movz(10, 0)
    a.cbz(21, "boot_j0_zero")
    a.sub_imm(13, 21, 1)
    a.add_reg(13, 12, 13, lsl=3)
    a.ldr_x(10, 13, 0)
    a.label("boot_j0_zero")
    a.add_reg(13, 12, 21, lsl=3)
    a.ldr_x(11, 13, 0)
    a.add_reg(0, 19, 10, lsl=5); a.str_x(0, SP, 96)
    a.ldr_x(1, 29, S_DT_PTR);  a.add_reg(1, 1, 10, lsl=3); a.str_x(1, SP, 104)
    a.ldr_x(2, 29, S_ACC_PTR); a.add_reg(2, 2, 10, lsl=3); a.str_x(2, SP, 112)
    a.ldr_x(3, 29, S_PDT_PTR); a.add_reg(3, 3, 10, lsl=3); a.str_x(3, SP, 120)
    a.sub_reg(4, 11, 10); a.str_x(4, SP, 128)

    # Load sk = s_base[k] -> store in B_BOOT_SK
    a.add_reg(9, 20, 21, lsl=5)
    a.ldp_q(14, 15, 9, 0)
    stp_csp(14, 15, B_BOOT_SK)

    # 1. Check no-arbitrage at lam = 0.0: f0 = lgd*prot_prev - sk*(rpv_prev + r0) > 1e-15 -> EXIT_NEG_HAZARD
    ldp_csp(2, 3, B_BOOT_PPREV)
    prep_ep4_args()
    a.bl("_eval_pillar_f0_4d")  # r0 in v8, v9
    ldp_csp(12, 13, B_BOOT_LGD)
    ldp_csp(14, 15, B_BOOT_SK)
    ldp_csp(16, 17, B_BOOT_PROTPREV)
    ldp_csp(18, 19, B_BOOT_RPVPREV)
    a.fadd_2d(8, 8, 18); a.fadd_2d(9, 9, 19)
    a.fmul_2d(16, 16, 12); a.fmul_2d(17, 17, 13)
    a.fmls_2d(16, 14, 8);  a.fmls_2d(17, 15, 9)  # f0_A, f0_B
    a.ldr_q(20, 28, a.coff("f0_eps"))
    a.fcmgt_2d(21, 16, 20); a.fcmgt_2d(22, 17, 20)
    a.orr_v(21, 21, 22)
    a.umov_x_d(9, 21, 0); a.umov_x_d(10, 21, 1); a.orr_reg(9, 9, 10)
    a.cbnz(9, "boot_err_neg")

    # 2. Check upper bracket at lam = MAX_HAZARD: fhi < 0 -> EXIT_NO_CONVERGE
    a.ldr_q(0, 28, a.coff("max_hazard")); a.mov_v(1, 0)
    ldp_csp(2, 3, B_BOOT_PPREV)
    prep_ep4_args()
    a.bl("_eval_pillar_val_4d")  # ph in v4,v5; rh in v8,v9
    ldp_csp(12, 13, B_BOOT_LGD)
    ldp_csp(14, 15, B_BOOT_SK)
    ldp_csp(16, 17, B_BOOT_PROTPREV)
    ldp_csp(18, 19, B_BOOT_RPVPREV)
    a.fadd_2d(4, 4, 16); a.fadd_2d(5, 5, 17)
    a.fadd_2d(8, 8, 18); a.fadd_2d(9, 9, 19)
    a.fmul_2d(4, 4, 12); a.fmul_2d(5, 5, 13)
    a.fmls_2d(4, 14, 8); a.fmls_2d(5, 15, 9)  # fhi_A, fhi_B
    a.movi_zero(20)
    a.fcmgt_2d(21, 20, 4); a.fcmgt_2d(22, 20, 5)
    a.orr_v(21, 21, 22)
    a.umov_x_d(9, 21, 0); a.umov_x_d(10, 21, 1); a.orr_reg(9, 9, 10)
    a.cbnz(9, "boot_err_noconv")

    # 3. Initialize lo=0, hi=MAX_HAZARD, lam=clamp(sk/lgd, 1e-8, 5.0)
    a.movi_zero(20); a.movi_zero(21); stp_csp(20, 21, B_BOOT_LO)
    a.ldr_q(20, 28, a.coff("max_hazard")); a.mov_v(21, 20); stp_csp(20, 21, B_BOOT_HI)
    ldp_csp(12, 13, B_BOOT_LGD)
    ldp_csp(14, 15, B_BOOT_SK)
    a.fdiv_2d(0, 14, 12); a.fdiv_2d(1, 15, 13)
    a.ldr_q(20, 28, a.coff("lo_init"))
    a.ldr_q(21, 28, a.coff("half_max_hazard"))
    a.fmax_2d(0, 0, 20); a.fmax_2d(1, 1, 20)
    a.fmin_2d(0, 0, 21); a.fmin_2d(1, 1, 21)

    # 4. Safeguarded Newton-Raphson loop (max 40 iterations; typically exits in 4!)
    a.movz(15, 40)  # x15 = iter countdown (preserved? _eval_pillar_4d doesn't touch x15!)
    a.label("boot_nr_loop")
    ldp_csp(2, 3, B_BOOT_PPREV)
    prep_ep4_args()
    a.bl("_eval_pillar_4d")
    # Save pk(v4,v5), rk(v8,v9), pend(v2,v3)
    stp_csp(4, 5, B_BOOT_PK)
    stp_csp(8, 9, B_BOOT_RK)
    stp_csp(2, 3, B_BOOT_PEND)

    ldp_csp(12, 13, B_BOOT_LGD)
    ldp_csp(14, 15, B_BOOT_SK)
    ldp_csp(16, 17, B_BOOT_PROTPREV)
    ldp_csp(18, 19, B_BOOT_RPVPREV)

    # f = lgd*(prot_prev + pk) - sk*(rpv_prev + rk) -> v4, v5
    a.fadd_2d(4, 4, 16); a.fadd_2d(5, 5, 17)
    a.fadd_2d(8, 8, 18); a.fadd_2d(9, 9, 19)
    a.fmul_2d(4, 4, 12); a.fmul_2d(5, 5, 13)
    a.fmls_2d(4, 14, 8); a.fmls_2d(5, 15, 9)

    # df = lgd*dpk - sk*drk -> v6, v7
    a.fmul_2d(6, 6, 12); a.fmul_2d(7, 7, 13)
    a.fmls_2d(6, 14, 10); a.fmls_2d(7, 15, 11)

    # Update bracket lo, hi
    ldp_csp(20, 21, B_BOOT_LO)
    ldp_csp(22, 23, B_BOOT_HI)
    a.movi_zero(24)
    # f_neg = (f < 0) = fcmgt(0, f) -> v25, v26
    a.fcmgt_2d(25, 24, 4); a.fcmgt_2d(26, 24, 5)
    a.bit_v(20, 0, 25); a.bit_v(21, 1, 26)  # lo = f_neg ? lam : lo
    a.bif_v(22, 0, 25); a.bif_v(23, 1, 26)  # hi = f_neg ? hi : lam
    stp_csp(20, 21, B_BOOT_LO)
    stp_csp(22, 23, B_BOOT_HI)

    # Check convergence: |f| < 1e-15 OR (hi - lo) < 1e-15
    a.ldr_q(24, 28, a.coff("f0_eps"))
    a.fabs_2d(25, 4); a.fabs_2d(26, 5)
    a.fcmgt_2d(25, 24, 25); a.fcmgt_2d(26, 24, 26)  # done_f
    a.fsub_2d(27, 22, 20); a.fsub_2d(28, 23, 21)    # hi - lo
    a.fcmgt_2d(27, 24, 27); a.fcmgt_2d(28, 24, 28)  # done_b
    a.orr_v(25, 25, 27); a.orr_v(26, 26, 28)        # done_A, done_B

    a.and_v(27, 25, 26)
    a.umov_x_d(9, 27, 0); a.umov_x_d(10, 27, 1); a.and_reg(9, 9, 10)
    a.cbnz(9, "boot_nr_converged")

    # Compute mid = 0.5*(lo + hi) -> v27, v28
    a.ldr_q(29, 28, a.coff("half"))
    a.fadd_2d(27, 20, 22); a.fmul_2d(27, 27, 29)
    a.fadd_2d(28, 21, 23); a.fmul_2d(28, 28, 29)

    # df_ok = (df > 1e-18) -> v29, v30
    a.ldr_q(31, 28, a.coff("df_eps"))
    a.fcmgt_2d(29, 6, 31); a.fcmgt_2d(30, 7, 31)
    # safe_df = df_ok ? df : 1.0 -> v6, v7
    a.ldr_q(31, 28, a.coff("one"))
    a.bif_v(6, 31, 29); a.bif_v(7, 31, 30)
    # cand = lam - f / safe_df -> v4, v5
    a.fdiv_2d(4, 4, 6); a.fdiv_2d(5, 5, 7)
    a.fsub_2d(4, 0, 4); a.fsub_2d(5, 1, 5)

    # in_b = (cand > lo) & (hi > cand) -> v8, v9
    a.fcmgt_2d(8, 4, 20);  a.fcmgt_2d(9, 5, 21)
    a.fcmgt_2d(10, 22, 4); a.fcmgt_2d(11, 23, 5)
    a.and_v(8, 8, 10);     a.and_v(9, 9, 11)
    # use_n = df_ok & in_b
    a.and_v(8, 8, 29);     a.and_v(9, 9, 30)
    # next_lam = use_n ? cand : mid -> v27, v28
    a.bit_v(27, 4, 8);     a.bit_v(28, 5, 9)
    # lam = done ? lam : next_lam
    a.bif_v(0, 27, 25);    a.bif_v(1, 28, 26)

    a.sub_imm(15, 15, 1)
    a.cbnz(15, "boot_nr_loop")

    # Post-loop check if 40 iterations hit
    ldp_csp(2, 3, B_BOOT_PPREV)
    prep_ep4_args()
    a.bl("_eval_pillar_4d")
    stp_csp(4, 5, B_BOOT_PK); stp_csp(8, 9, B_BOOT_RK); stp_csp(2, 3, B_BOOT_PEND)
    ldp_csp(12, 13, B_BOOT_LGD); ldp_csp(14, 15, B_BOOT_SK)
    ldp_csp(16, 17, B_BOOT_PROTPREV); ldp_csp(18, 19, B_BOOT_RPVPREV)
    a.fadd_2d(4, 4, 16); a.fadd_2d(5, 5, 17)
    a.fadd_2d(8, 8, 18); a.fadd_2d(9, 9, 19)
    a.fmul_2d(4, 4, 12); a.fmul_2d(5, 5, 13)
    a.fmls_2d(4, 14, 8); a.fmls_2d(5, 15, 9)
    a.fabs_2d(4, 4); a.fabs_2d(5, 5)
    a.ldr_q(20, 28, a.coff("conv_fallback_tol"))
    a.fcmgt_2d(21, 4, 20); a.fcmgt_2d(22, 5, 20)
    a.orr_v(21, 21, 22)
    a.umov_x_d(9, 21, 0); a.umov_x_d(10, 21, 1); a.orr_reg(9, 9, 10)
    a.cbnz(9, "boot_err_noconv")

    # 5. Pillar converged! Update surv, prot_prev, rpv_prev, p_prev and store outputs
    a.label("boot_nr_converged")
    # Compute dt_p = sum(dt[j0..j1-1]) -> v16
    prep_ep4_args()  # x1=&dt[j0], x4=count
    a.movi_zero(16)
    a.label("boot_dtp_loop")
    a.ld1r_2d(17, 1)
    a.fadd_2d(16, 16, 17)
    a.add_imm(1, 1, 8)
    a.sub_imm(4, 4, 1)
    a.cbnz(4, "boot_dtp_loop")

    # surv_prev *= exp(-lam * dt_p) via dual-bank _exp_4d!
    ldp_csp(14, 15, B_BOOT_SURVPREV)
    a.fneg_2d(17, 16)
    a.fmul_2d(18, 0, 17); a.fmul_2d(19, 1, 17); a.bl("_exp_4d")
    a.fmul_2d(14, 14, 18); a.fmul_2d(15, 15, 19)
    stp_csp(14, 15, B_BOOT_SURVPREV)

    # prot_prev += pk, rpv_prev += rk, p_prev = pend
    ldp_csp(4, 5, B_BOOT_PK); ldp_csp(6, 7, B_BOOT_PROTPREV)
    a.fadd_2d(6, 6, 4); a.fadd_2d(7, 7, 5); stp_csp(6, 7, B_BOOT_PROTPREV)

    ldp_csp(8, 9, B_BOOT_RK); ldp_csp(10, 11, B_BOOT_RPVPREV)
    a.fadd_2d(10, 10, 8); a.fadd_2d(11, 11, 9); stp_csp(10, 11, B_BOOT_RPVPREV)

    ldp_csp(2, 3, B_BOOT_PEND); stp_csp(2, 3, B_BOOT_PPREV)

    # Store optional lam_out[k], surv_out[k] and mandatory prot_out[k], rpv_out[k], p_out[k]
    a.lsl_imm(9, 21, 5)
    a.cbz(23, "boot_skip_lam")
    a.add_reg(10, 23, 9); a.stp_q(0, 1, 10, 0)
    a.label("boot_skip_lam")
    a.cbz(24, "boot_skip_surv")
    a.add_reg(10, 24, 9); a.stp_q(14, 15, 10, 0)
    a.label("boot_skip_surv")
    a.add_reg(10, 25, 9); a.stp_q(6, 7, 10, 0)
    a.add_reg(10, 26, 9); a.stp_q(10, 11, 10, 0)
    a.add_reg(10, 27, 9); a.stp_q(2, 3, 10, 0)

    a.add_imm(21, 21, 1)
    a.b("boot_k_loop")

    a.label("boot_ok");         a.movz(0, EXIT_OK);          a.b("boot_ret")
    a.label("boot_err_neg");    a.movz(0, EXIT_NEG_HAZARD);  a.b("boot_ret")
    a.label("boot_err_noconv"); a.movz(0, EXIT_NO_CONVERGE); a.b("boot_ret")

    a.label("boot_ret")
    a.ldr_x(19, SP, 16); a.ldr_x(20, SP, 24)
    a.ldr_x(21, SP, 32); a.ldr_x(22, SP, 40)
    a.ldr_x(23, SP, 48); a.ldr_x(24, SP, 56)
    a.ldr_x(25, SP, 64); a.ldr_x(26, SP, 72)
    a.ldr_x(27, SP, 80)
    a.ldp_x_post(29, LR, SP, 144)
    a.ret()

    # ==================================================================
    # Package Standalone ARM64 Mach-O Binary (<= 65,536 B, ZERO dylibs)
    # ==================================================================
    code_size = len(a.insns) * 4
    const_rel = (code_size + 15) & ~15
    code_bytes = a.resolve(const_rel)
    const_bytes = a.const_bytes()

    PAGE = 0x4000
    VMADDR = 0x100000000
    code_off = 0x1000
    const_off = code_off + const_rel
    text_end = const_off + len(const_bytes)
    text_size_aligned = (text_end + PAGE - 1) & ~(PAGE - 1)
    assert text_size_aligned <= 0xC000, f"__TEXT too large: {text_size_aligned}"

    lc_pagezero = struct.pack("<II16sQQQQiiii", 0x19, 72, b"__PAGEZERO", 0, VMADDR, 0, 0, 0, 0, 0, 0)
    sect_text = struct.pack(
        "<16s16sQQIIIIIIII",
        b"__text", b"__TEXT",
        VMADDR + code_off, len(code_bytes),
        code_off, 2, 0, 0, 0x80000400, 0, 0, 0,
    )
    sect_const = struct.pack(
        "<16s16sQQIIIIIIII",
        b"__const", b"__TEXT",
        VMADDR + const_off, len(const_bytes),
        const_off, 4, 0, 0, 0, 0, 0, 0,
    )
    lc_text = (
        struct.pack(
            "<II16sQQQQiiii",
            0x19, 72 + 160, b"__TEXT",
            VMADDR, text_size_aligned, 0, text_size_aligned,
            5, 5, 2, 0,
        )
        + sect_text
        + sect_const
    )

    sym_off = text_size_aligned
    nlist = struct.pack("<IBBHQ", 1, 0x0F, 1, 0, VMADDR + code_off)
    strtab = b"\x00_start\x00\x00"
    str_off = sym_off + len(nlist)
    link_size = len(nlist) + len(strtab)
    lc_linkedit = struct.pack(
        "<II16sQQQQiiii",
        0x19, 72, b"__LINKEDIT",
        VMADDR + text_size_aligned, PAGE, text_size_aligned, link_size,
        1, 1, 0, 0,
    )
    lc_symtab = struct.pack("<IIIIII", 2, 24, sym_off, 1, str_off, len(strtab))
    lc_dylinker = struct.pack("<III", 0x0E, 32, 12) + b"/usr/lib/dyld\x00\x00\x00\x00\x00\x00\x00"
    lc_build = struct.pack("<IIIIII", 0x32, 24, 1, 0x000E0000, 0x000E0000, 0)
    lc_main = struct.pack("<IIQQ", 0x80000028, 24, code_off, 0)

    cmds = lc_pagezero + lc_text + lc_linkedit + lc_symtab + lc_dylinker + lc_build + lc_main
    assert 32 + len(cmds) <= code_off
    hdr = struct.pack("<IIIIIIII", 0xFEEDFACF, 0x0100000C, 0, 2, 7, len(cmds), 0x00200085, 0)

    img = bytearray(text_size_aligned + link_size)
    img[0:32] = hdr
    img[32 : 32 + len(cmds)] = cmds
    img[code_off : code_off + len(code_bytes)] = code_bytes
    img[const_off : const_off + len(const_bytes)] = const_bytes
    img[sym_off : sym_off + len(nlist)] = nlist
    img[str_off : str_off + len(strtab)] = strtab

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(img)
    out_path.chmod(0o755)
    subprocess.run(["codesign", "-f", "-s", "-", str(out_path)], check=True, capture_output=True)

    final_size = out_path.stat().st_size
    assert final_size <= 65536, f"Binary size {final_size} exceeds 65,536 byte cap!"
    print(
        f"[emit] {out_path.relative_to(REPO_ROOT)}: {final_size:,} bytes "
        f"({len(a.insns)} insns = {len(code_bytes):,} B code, {len(const_bytes):,} B consts)"
    )
    return final_size


def _emit_estrin7_fma_4d(a: Arm64Asm, base_off: int, dst_a: int, dst_b: int, m_a: int, m_b: int) -> None:
    """Pure-FMA Estrin-7 matching C vfmaq_f64 order: (c0+c1*u) + u2*(c2+c3*u) + u4*((c4+c5*u)+u2*(c6+c7*u))."""
    a.ldp_q(28, 29, 28, base_off + 6 * 16)
    a.mov_v(m_a, 28); a.mov_v(m_b, 28)
    a.fmla_2d(m_a, 16, 29); a.fmla_2d(m_b, 17, 29)
    a.ldp_q(28, 29, 28, base_off + 4 * 16)
    a.mov_v(30, 28)
    a.fmla_2d(28, 16, 29); a.fmla_2d(30, 17, 29)
    a.fmla_2d(28, 18, m_a); a.fmla_2d(30, 19, m_b)

    a.ldp_q(m_a, 29, 28, base_off + 2 * 16)
    a.mov_v(m_b, m_a)
    a.fmla_2d(m_a, 16, 29); a.fmla_2d(m_b, 17, 29)

    a.ldp_q(dst_a, 29, 28, base_off + 0 * 16)
    a.mov_v(dst_b, dst_a)
    a.fmla_2d(dst_a, 16, 29); a.fmla_2d(dst_b, 17, 29)
    a.fmla_2d(dst_a, 18, m_a); a.fmla_2d(dst_b, 19, m_b)
    a.fmla_2d(dst_a, 20, 28); a.fmla_2d(dst_b, 21, 30)


def _emit_estrin6_fma_4d(a: Arm64Asm, base_off: int, dst_a: int, dst_b: int, m_a: int, m_b: int) -> None:
    """Pure-FMA Estrin-6 matching C vfmaq_f64 order."""
    a.ldp_q(28, 29, 28, base_off + 4 * 16)
    a.ldr_q(31, 28, base_off + 6 * 16)
    a.mov_v(30, 28)
    a.fmla_2d(28, 16, 29); a.fmla_2d(30, 17, 29)
    a.fmla_2d(28, 18, 31); a.fmla_2d(30, 19, 31)

    a.ldp_q(m_a, 29, 28, base_off + 2 * 16)
    a.mov_v(m_b, m_a)
    a.fmla_2d(m_a, 16, 29); a.fmla_2d(m_b, 17, 29)

    a.ldp_q(dst_a, 29, 28, base_off + 0 * 16)
    a.mov_v(dst_b, dst_a)
    a.fmla_2d(dst_a, 16, 29); a.fmla_2d(dst_b, 17, 29)
    a.fmla_2d(dst_a, 18, m_a); a.fmla_2d(dst_b, 19, m_b)
    a.fmla_2d(dst_a, 20, 28); a.fmla_2d(dst_b, 21, 30)


def _emit_estrin4_fma_4d(a: Arm64Asm, base_off: int, dst_a: int, dst_b: int) -> None:
    """Pure-FMA Estrin-4 matching C vfmaq_f64 order."""
    a.ldp_q(28, 29, 28, base_off + 2 * 16)
    a.ldr_q(31, 28, base_off + 4 * 16)
    a.mov_v(30, 28)
    a.fmla_2d(28, 16, 29); a.fmla_2d(30, 17, 29)
    a.fmla_2d(28, 18, 31); a.fmla_2d(30, 19, 31)

    a.ldp_q(dst_a, 29, 28, base_off + 0 * 16)
    a.mov_v(dst_b, dst_a)
    a.fmla_2d(dst_a, 16, 29); a.fmla_2d(dst_b, 17, 29)
    a.fmla_2d(dst_a, 18, 28); a.fmla_2d(dst_b, 19, 30)


def _emit_estrin7_4d(a: Arm64Asm, base_off: int, dst_a: int, dst_b: int) -> None:
    """Evaluate degree-7 polynomial (< 0.5 ULP for |u|<0.05) for Bank A & Bank B.

    Formula: ((c0 + c1*u) + u2*(c2 + c3*u)) + u4*((c4 + c5*u) + u2*(c6 + c7*u))
    Result in (dst_a, dst_b). Clobbers ONLY v28..v31.
    """
    a.ldp_q(28, 29, 28, base_off + 6 * 16)    # c6, c7
    a.mov_v(dst_a, 28); a.mov_v(dst_b, 28)
    a.fmla_2d(dst_a, 16, 29); a.fmla_2d(dst_b, 17, 29)   # c6 + c7*u

    a.ldp_q(28, 29, 28, base_off + 4 * 16)    # c4, c5
    a.mov_v(30, 28)
    a.fmla_2d(28, 16, 29); a.fmla_2d(30, 17, 29)         # c4 + c5*u
    a.fmla_2d(28, 18, dst_a); a.fmla_2d(30, 19, dst_b)   # top = (c4+c5*u) + u2*(c6+c7*u)

    a.ldp_q(dst_a, 29, 28, base_off + 2 * 16)  # c2, c3
    a.mov_v(dst_b, dst_a)
    a.fmla_2d(dst_a, 16, 29); a.fmla_2d(dst_b, 17, 29)   # mid = c2 + c3*u

    a.ldp_q(31, 29, 28, base_off + 0 * 16)    # c0, c1
    a.fmul_2d(dst_a, 18, dst_a); a.fmul_2d(dst_b, 19, dst_b)  # u2 * mid
    a.fadd_2d(dst_a, dst_a, 31); a.fadd_2d(dst_b, dst_b, 31)  # c0 + u2 * mid
    a.fmla_2d(dst_a, 16, 29);    a.fmla_2d(dst_b, 17, 29)     # + c1 * u
    a.fmla_2d(dst_a, 20, 28);    a.fmla_2d(dst_b, 21, 30)     # + u4 * top


def _emit_estrin6_4d(a: Arm64Asm, base_off: int, dst_a: int, dst_b: int) -> None:
    """Evaluate degree-6 polynomial (< 0.1 ULP on AoD for |u|<0.05) for Bank A & Bank B."""
    a.ldp_q(28, 29, 28, base_off + 4 * 16)    # c4, c5
    a.ldr_q(31, 28, base_off + 6 * 16)        # c6
    a.mov_v(30, 28)
    a.fmla_2d(28, 16, 29); a.fmla_2d(30, 17, 29)         # c4 + c5*u
    a.fmla_2d(28, 18, 31); a.fmla_2d(30, 19, 31)         # top = c4 + c5*u + c6*u2

    a.ldp_q(dst_a, 29, 28, base_off + 2 * 16)  # c2, c3
    a.mov_v(dst_b, dst_a)
    a.fmla_2d(dst_a, 16, 29); a.fmla_2d(dst_b, 17, 29)   # mid = c2 + c3*u

    a.ldp_q(31, 29, 28, base_off + 0 * 16)    # c0, c1
    a.fmul_2d(dst_a, 18, dst_a); a.fmul_2d(dst_b, 19, dst_b)
    a.fadd_2d(dst_a, dst_a, 31); a.fadd_2d(dst_b, dst_b, 31)
    a.fmla_2d(dst_a, 16, 29);    a.fmla_2d(dst_b, 17, 29)
    a.fmla_2d(dst_a, 20, 28);    a.fmla_2d(dst_b, 21, 30)


def _emit_estrin4_4d(a: Arm64Asm, base_off: int, dst_a: int, dst_b: int) -> None:
    """Evaluate degree-4 polynomial (exact to <1e-8 on |u|<0.05 for Newton derivative chi)."""
    a.ldp_q(dst_a, 29, 28, base_off + 2 * 16)  # c2, c3
    a.ldr_q(30, 28, base_off + 4 * 16)         # c4
    a.mov_v(dst_b, dst_a)
    a.fmla_2d(dst_a, 16, 29); a.fmla_2d(dst_b, 17, 29)   # c2 + c3*u
    a.fmla_2d(dst_a, 18, 30); a.fmla_2d(dst_b, 19, 30)   # c2 + c3*u + c4*u2

    a.ldp_q(31, 29, 28, base_off + 0 * 16)     # c0, c1
    a.fmul_2d(dst_a, 18, dst_a); a.fmul_2d(dst_b, 19, dst_b)
    a.fadd_2d(dst_a, dst_a, 31); a.fadd_2d(dst_b, dst_b, 31)
    a.fmla_2d(dst_a, 16, 29);    a.fmla_2d(dst_b, 17, 29)


if __name__ == "__main__":
    out = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else OUT_BIN
    build_cds_arm64(out)
