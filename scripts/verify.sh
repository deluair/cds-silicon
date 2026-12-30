#!/usr/bin/env bash
# Keep Python assertions active even when the caller enables optimization.
unset PYTHONOPTIMIZE
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "=== 1. Zero .github / Zero Workflows (\$0.00 CI Rule) ==="
if [ -e ".github" ]; then
    echo "FAIL: .github directory exists!" >&2
    exit 1
fi
echo "PASS: zero .github directory"

echo "=== 2. Privacy & Hygiene Scan (All Tracked Files, Zero Self-Exemptions) ==="
python3 - <<'PY'
import os
import re
import subprocess
import sys
from pathlib import Path

# Generic patterns that carry ZERO private hostnames/usernames and never match themselves
generic_patterns = [
    re.compile(r"/Users/[a-zA-Z0-9._-]+"),
    re.compile(r"/home/[a-zA-Z0-9._-]+"),
    re.compile(r"/tmp/[a-zA-Z0-9._-]+"),
    re.compile(r"[A-Za-z0-9._%+-]+@gmail\.com"),
    re.compile(r"[A-Za-z0-9._%+-]+@utk\.edu"),
]

# Optional external untracked denylist file via environment variable
extra_patterns: list[re.Pattern[str]] = []
deny_file = os.environ.get("CDS_PRIVACY_DENYLIST_FILE")
if deny_file and Path(deny_file).is_file():
    for line in Path(deny_file).read_text(encoding="utf-8").splitlines():
        tok = line.strip()
        if tok and not tok.startswith("#"):
            extra_patterns.append(re.compile(tok))

tracked = subprocess.check_output(["git", "ls-files"], text=True).splitlines()
checked_exts = {".py", ".c", ".h", ".sh", ".md", ".json", ".txt"}
scanned = 0
for rel in tracked:
    p = Path(rel)
    if not p.is_file() or p.suffix not in checked_exts:
        continue
    scanned += 1
    txt = p.read_text(encoding="utf-8", errors="ignore")
    for pat in (*generic_patterns, *extra_patterns):
        m = pat.search(txt)
        if m:
            print(f"FAIL: privacy pattern {pat.pattern!r} matched {m.group(0)!r} in {rel}", file=sys.stderr)
            sys.exit(1)

# Also verify zero ICE BofA raw CSVs are tracked in git
ice_tracked = [f for f in tracked if f.startswith("data/raw/BAML")]
if ice_tracked:
    print(f"FAIL: ICE BofA CSVs must not be tracked in git: {ice_tracked}", file=sys.stderr)
    sys.exit(1)

print(f"PASS: scanned all {scanned} tracked text files (zero exemptions, zero leaks, zero ICE CSVs tracked)")
PY

echo "=== 3. Verify Pinned FRED Data Manifest (Read-Only Fail-Closed) ==="
python3 scripts/fetch_data.py --verify

echo "=== 4. Build All Three Binaries ==="
mkdir -p dist data/work
clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra -Werror c/cds_scalar.c -o dist/cds_c -lm
clang -O3 -mcpu=native -Wall -Wextra -Werror c/cds_simd.c -o dist/cds_c_simd -lm
python3 emitter/build_cds_arm64.py dist/cds_arm64

echo "=== 5. Binary Receipts (Size & SHA-256) ==="
for b in dist/cds_arm64 dist/cds_c dist/cds_c_simd; do
    sz=$(stat -f%z "$b")
    h=$(shasum -a 256 "$b" | awk '{print $1}')
    printf "  %-16s %8d bytes  sha256=%s\n" "$b" "$sz" "$h"
done

echo "=== 6. Standalone ARM64 Mach-O & Operand-Aware Disassembly Audit ==="
ARM_SZ=$(stat -f%z dist/cds_arm64)
if [ "$ARM_SZ" -gt 65536 ]; then
    echo "FAIL: dist/cds_arm64 size $ARM_SZ > 65536" >&2
    exit 1
fi
OT_LINES=$(otool -L dist/cds_arm64 | wc -l | tr -d ' ')
if [ "$OT_LINES" -ne 1 ]; then
    echo "FAIL: dist/cds_arm64 has dynamic library imports!" >&2
    otool -L dist/cds_arm64 >&2
    exit 1
fi
NM_OUT=$(nm -u dist/cds_arm64)
if [ -n "$NM_OUT" ]; then
    echo "FAIL: dist/cds_arm64 has undefined symbols!" >&2
    exit 1
fi
codesign -vvv dist/cds_arm64

python3 - <<'PY'
import re
import subprocess
import sys

dis = subprocess.check_output(["objdump", "-d", "dist/cds_arm64"], text=True)
if re.search(r"\b[xw]18\b", dis):
    print("FAIL: forbidden Darwin register x18/w18 found in disassembly!", file=sys.stderr)
    sys.exit(1)
if re.search(r"\budf\b", dis):
    print("FAIL: undefined instruction udf found in disassembly!", file=sys.stderr)
    sys.exit(1)

# Full operand-aware register-31 (sp vs xzr/wzr) audit across every instruction
insns = 0
neon = 0
for line in dis.splitlines():
    m = re.match(r"^\s*[0-9a-f]+:\s+[0-9a-f]{8}\s+(\S+)(?:\s+(.*))?$", line)
    if not m:
        continue
    insns += 1
    mnem = m.group(1).lower()
    ops = (m.group(2) or "").lower()
    if re.search(r"\.(2d|16b|8b|4s|2s)\b|\b(ld1r|ldp\s+q|stp\s+q|ldr\s+q|str\s+q|fmaxp|fminp)\b", line):
        neon += 1
    # xzr/wzr is NEVER legal as a base address register inside [...]
    if re.search(r"\[\s*[xw]zr\b", ops):
        print(f"FAIL: illegal xzr/wzr base register in: {line}", file=sys.stderr)
        sys.exit(1)
    # sp is ONLY legal in add/sub/adds/subs/cmp/cmn/mov or inside memory operand [...]
    if re.search(r"\bsp\b", ops):
        allowed_sp_mnems = {"add", "sub", "adds", "subs", "cmp", "cmn", "mov", "ldr", "str", "ldp", "stp", "ldrb", "strb", "ldrh", "strh"}
        if mnem not in allowed_sp_mnems:
            print(f"FAIL: illegal sp usage in mnemonic {mnem!r}: {line}", file=sys.stderr)
            sys.exit(1)
        if mnem in {"ldr", "str", "ldp", "stp", "ldrb", "strb", "ldrh", "strh"}:
            # sp must appear inside [...] only, never as transferred data register
            before_bracket = ops.split("[", 1)[0]
            if re.search(r"\bsp\b", before_bracket):
                print(f"FAIL: illegal sp as transfer register in: {line}", file=sys.stderr)
                sys.exit(1)

print(f"PASS: operand-aware disassembly audit clean ({insns} insns, {neon} NEON ops, 0 x18/udf, 0 illegal sp/xzr/wzr)")
PY

echo "=== 7. Run Benchmarks, Empirical Grid & Charts ==="
python3 scripts/run_benchmarks.py
python3 scripts/generate_charts.py

echo "=== 8. Run Full Pytest Suite ==="
python3 -m pytest -v tests/test_cds_silicon.py

echo "=== ALL GATES PASSED ==="
