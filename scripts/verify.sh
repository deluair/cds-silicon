#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "=== 1. Zero .github / Zero Workflows (\$0.00 CI Rule) ==="
if [ -e ".github" ]; then
    echo "FAIL: .github directory exists!" >&2
    exit 1
fi
echo "PASS: zero .github directory"

echo "=== 2. Privacy & Hygiene Scan ==="
python3 - <<'PY'
from pathlib import Path
import sys
root = Path(".")
# Construct patterns dynamically so this script carries zero private literals
bad = [
    "/" + "Users/",
    "/" + "tmp/",
    "dulal" + "m5",
    "agent" + "box",
    "dot" + "files",
    "gmail" + ".com",
]
bad_hosts = [r"\bmm4\b", r"\bm4\b", r"\bms5\b"]
import re
for p in sorted(root.rglob("*")):
    if ".git" in p.parts or (len(p.parts) >= 2 and p.parts[0] == "data" and p.parts[1] == "work"):
        continue
    if p.is_file() and p.suffix in {".py", ".c", ".h", ".sh", ".md", ".json"}:
        if p.name in {"verify.sh", "test_cds_silicon.py"}:
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for b in bad:
            if b in txt:
                print(f"FAIL: private literal found in {p}", file=sys.stderr)
                sys.exit(1)
        for pat in bad_hosts:
            if re.search(pat, txt):
                print(f"FAIL: private hostname pattern {pat} found in {p}", file=sys.stderr)
                sys.exit(1)
print("PASS: zero private paths, emails, or hostnames")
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

echo "=== 6. Standalone ARM64 Mach-O & Disassembly Audit ==="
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
BAD_INSNS=$({ objdump -d dist/cds_arm64 | grep -E '\b[xw]18\b|\budf\b' || true; } | wc -l | tr -d ' ')
if [ "$BAD_INSNS" -ne 0 ]; then
    echo "FAIL: forbidden x18/udf found in dist/cds_arm64 disassembly!" >&2
    exit 1
fi
NEON_CNT=$(objdump -d dist/cds_arm64 | grep -E '\.(2d|16b)\b' | wc -l | tr -d ' ')
echo "PASS: dist/cds_arm64 ($ARM_SZ B, 0 dylibs, 0 undefs, valid codesign, 0 x18/udf, $NEON_CNT NEON .2d/.16b ops)"

echo "=== 7. Run Benchmarks, Empirical Grid & Charts ==="
python3 scripts/run_benchmarks.py
python3 scripts/generate_charts.py

echo "=== 8. Run Full Pytest Suite ==="
pytest -v tests/test_cds_silicon.py

echo "=== ALL GATES PASSED ==="
