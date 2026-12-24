#!/usr/bin/env python3
"""Fetch and verify primary public FRED Treasury/SOFR and ICE BofA OAS credit data.

All 25 series are fetched directly from Federal Reserve Economic Data (FRED)
public CSV endpoints and pinned by SHA-256 in data/manifest.json.

--verify is strictly read-only, fail-closed on the exact expected file set
(rejecting both missing and unexpected extra entries), and mutually exclusive
with --download and --refresh.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"
MANIFEST_PATH = REPO_ROOT / "data" / "manifest.json"
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"

# Exact expected set of 25 public FRED series
EXPECTED_SERIES: Dict[str, Dict[str, object]] = {
    # Federal Reserve Board H.15 Treasury Constant Maturity & SOFR Discount Curve
    "DGS1MO": {"group": "discount", "tenor_years": 1.0 / 12.0, "unit": "percent", "desc": "1-Month Treasury Constant Maturity Rate"},
    "DGS3MO": {"group": "discount", "tenor_years": 0.25, "unit": "percent", "desc": "3-Month Treasury Constant Maturity Rate"},
    "DGS6MO": {"group": "discount", "tenor_years": 0.50, "unit": "percent", "desc": "6-Month Treasury Constant Maturity Rate"},
    "DGS1": {"group": "discount", "tenor_years": 1.0, "unit": "percent", "desc": "1-Year Treasury Constant Maturity Rate"},
    "DGS2": {"group": "discount", "tenor_years": 2.0, "unit": "percent", "desc": "2-Year Treasury Constant Maturity Rate"},
    "DGS3": {"group": "discount", "tenor_years": 3.0, "unit": "percent", "desc": "3-Year Treasury Constant Maturity Rate"},
    "DGS5": {"group": "discount", "tenor_years": 5.0, "unit": "percent", "desc": "5-Year Treasury Constant Maturity Rate"},
    "DGS7": {"group": "discount", "tenor_years": 7.0, "unit": "percent", "desc": "7-Year Treasury Constant Maturity Rate"},
    "DGS10": {"group": "discount", "tenor_years": 10.0, "unit": "percent", "desc": "10-Year Treasury Constant Maturity Rate"},
    "DGS20": {"group": "discount", "tenor_years": 20.0, "unit": "percent", "desc": "20-Year Treasury Constant Maturity Rate"},
    "DGS30": {"group": "discount", "tenor_years": 30.0, "unit": "percent", "desc": "30-Year Treasury Constant Maturity Rate"},
    "SOFR": {"group": "discount", "tenor_years": 1.0 / 360.0, "unit": "percent", "desc": "Secured Overnight Financing Rate"},
    # ICE BofA US Corporate & High-Yield Option-Adjusted Spreads by Rating Tier
    "BAMLC0A1CAAA": {"group": "oas_rating", "rating": "AAA", "coupon_bps": 100.0, "unit": "percent", "desc": "ICE BofA AAA US Corporate Index OAS"},
    "BAMLC0A2CAA": {"group": "oas_rating", "rating": "AA", "coupon_bps": 100.0, "unit": "percent", "desc": "ICE BofA AA US Corporate Index OAS"},
    "BAMLC0A3CA": {"group": "oas_rating", "rating": "A", "coupon_bps": 100.0, "unit": "percent", "desc": "ICE BofA Single-A US Corporate Index OAS"},
    "BAMLC0A4CBBB": {"group": "oas_rating", "rating": "BBB", "coupon_bps": 100.0, "unit": "percent", "desc": "ICE BofA BBB US Corporate Index OAS"},
    "BAMLH0A1HYBB": {"group": "oas_rating", "rating": "BB", "coupon_bps": 500.0, "unit": "percent", "desc": "ICE BofA BB US High Yield Index OAS"},
    "BAMLH0A2HYB": {"group": "oas_rating", "rating": "B", "coupon_bps": 500.0, "unit": "percent", "desc": "ICE BofA Single-B US High Yield Index OAS"},
    "BAMLH0A3HYC": {"group": "oas_rating", "rating": "CCC", "coupon_bps": 500.0, "unit": "percent", "desc": "ICE BofA CCC & Lower US High Yield Index OAS"},
    # ICE BofA US Corporate OAS Maturity Buckets (Term-Structure Shape)
    "BAMLC1A0C13Y": {"group": "oas_maturity", "bucket": "1-3Y", "mid_years": 2.0, "unit": "percent", "desc": "ICE BofA 1-3 Year US Corporate Index OAS"},
    "BAMLC2A0C35Y": {"group": "oas_maturity", "bucket": "3-5Y", "mid_years": 4.0, "unit": "percent", "desc": "ICE BofA 3-5 Year US Corporate Index OAS"},
    "BAMLC3A0C57Y": {"group": "oas_maturity", "bucket": "5-7Y", "mid_years": 6.0, "unit": "percent", "desc": "ICE BofA 5-7 Year US Corporate Index OAS"},
    "BAMLC4A0C710Y": {"group": "oas_maturity", "bucket": "7-10Y", "mid_years": 8.5, "unit": "percent", "desc": "ICE BofA 7-10 Year US Corporate Index OAS"},
    "BAMLC7A0C1015Y": {"group": "oas_maturity", "bucket": "10-15Y", "mid_years": 12.5, "unit": "percent", "desc": "ICE BofA 10-15 Year US Corporate Index OAS"},
    "BAMLC8A0C15PY": {"group": "oas_maturity", "bucket": "15Y+", "mid_years": 20.0, "unit": "percent", "desc": "ICE BofA 15+ Year US Corporate Index OAS"},
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def inspect_csv(path: Path, series_id: str) -> Dict[str, object]:
    raw = path.read_bytes()
    digest = sha256_bytes(raw)
    text = raw.decode("utf-8")
    reader = csv.reader(text.splitlines())
    header = next(reader, None)
    if header is None or len(header) != 2 or header[1] != series_id:
        raise ValueError(f"{path.name}: unexpected CSV header {header!r}, expected [date, {series_id!r}]")
    total_rows = 0
    valid_rows = 0
    first_valid_date = None
    last_valid_date = None
    last_valid_val = None
    for row in reader:
        if len(row) != 2:
            continue
        total_rows += 1
        d_str, v_str = row[0].strip(), row[1].strip()
        if not v_str or v_str == ".":
            continue
        try:
            val = float(v_str)
        except ValueError:
            continue
        valid_rows += 1
        if first_valid_date is None:
            first_valid_date = d_str
        last_valid_date = d_str
        last_valid_val = val
    if valid_rows == 0:
        raise ValueError(f"{path.name}: zero valid numeric rows")
    return {
        "file": f"data/raw/{series_id}.csv",
        "url": FRED_CSV_URL.format(series_id=series_id),
        "sha256": digest,
        "bytes": len(raw),
        "total_rows": total_rows,
        "valid_rows": valid_rows,
        "first_valid_date": first_valid_date,
        "last_valid_date": last_valid_date,
        "last_valid_value": last_valid_val,
        **EXPECTED_SERIES[series_id],
    }


def download_one(series_id: str, dest: Path, force: bool) -> Tuple[str, int]:
    if dest.exists() and not force:
        return series_id, dest.stat().st_size
    url = FRED_CSV_URL.format(series_id=series_id)
    req = urllib.request.Request(url, headers={"User-Agent": "cds-silicon-data-fetcher/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status} for {series_id}")
        payload = resp.read()
    if len(payload) < 64 or series_id.encode("ascii") not in payload[:128]:
        raise RuntimeError(f"Malformed FRED payload for {series_id} ({len(payload)} bytes)")
    tmp = dest.with_suffix(".csv.tmp")
    tmp.write_bytes(payload)
    tmp.replace(dest)
    return series_id, len(payload)


def do_fetch(force: bool) -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    # Remove any stray files outside the expected set during refresh
    expected_names = {f"{sid}.csv" for sid in EXPECTED_SERIES}
    for p in RAW_DIR.iterdir():
        if p.name not in expected_names:
            p.unlink()

    errors: List[str] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {
            pool.submit(download_one, sid, RAW_DIR / f"{sid}.csv", force): sid
            for sid in EXPECTED_SERIES
        }
        for fut in as_completed(futs):
            sid = futs[fut]
            try:
                _, nbytes = fut.result()
                print(f"[fetch] {sid:<16} {nbytes:>10,} bytes")
            except Exception as exc:
                errors.append(f"{sid}: {exc}")

    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1

    series_meta: Dict[str, Dict[str, object]] = {}
    for sid in sorted(EXPECTED_SERIES):
        series_meta[sid] = inspect_csv(RAW_DIR / f"{sid}.csv", sid)

    manifest = {
        "schema_version": 1,
        "fetched_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "Federal Reserve Economic Data (FRED): Board of Governors H.15 Treasury & SOFR; ICE Data Indices LLC BofA US Corporate & High Yield OAS",
        "proxy_disclosure": (
            "Public FRED ICE BofA US Corporate & High Yield OAS rating and maturity-bucket term structures "
            "are mapped transparently into ISDA CDS par-spread curve quotes (1Y/3Y/5Y/7Y/10Y IMM tenors, "
            "100 bp IG / 500 bp HY standard coupons, 40% recovery baseline + 20%/60% sensitivity). "
            "Exact ISDA Standard Model reference validation fixtures are included alongside the empirical panel."
        ),
        "series_count": len(series_meta),
        "series": series_meta,
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[manifest] wrote {MANIFEST_PATH.relative_to(REPO_ROOT)} ({len(series_meta)} series)")
    return 0


def do_verify() -> int:
    """Strictly read-only fail-closed verification of exact expected file set and SHA-256."""
    if not MANIFEST_PATH.is_file():
        print("FAIL: data/manifest.json missing", file=sys.stderr)
        return 2
    if not RAW_DIR.is_dir():
        print("FAIL: data/raw directory missing", file=sys.stderr)
        return 2

    try:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"FAIL: unreadable data/manifest.json: {exc}", file=sys.stderr)
        return 2

    if not isinstance(manifest, dict) or not isinstance(manifest.get("series"), dict):
        print("FAIL: malformed data/manifest.json schema", file=sys.stderr)
        return 2

    manifest_keys = set(manifest["series"].keys())
    expected_keys = set(EXPECTED_SERIES.keys())
    missing_keys = sorted(expected_keys - manifest_keys)
    extra_keys = sorted(manifest_keys - expected_keys)
    if missing_keys or extra_keys:
        print(
            f"FAIL: manifest series set mismatch (missing={missing_keys}, extra={extra_keys})",
            file=sys.stderr,
        )
        return 3

    if manifest.get("series_count") != len(expected_keys):
        print(
            f"FAIL: manifest series_count={manifest.get('series_count')} != {len(expected_keys)}",
            file=sys.stderr,
        )
        return 3

    actual_files = {p.name for p in RAW_DIR.iterdir()}
    expected_files = {f"{sid}.csv" for sid in expected_keys}
    missing_files = sorted(expected_files - actual_files)
    extra_files = sorted(actual_files - expected_files)
    if missing_files or extra_files:
        print(
            f"FAIL: data/raw file set mismatch (missing={missing_files}, extra={extra_files})",
            file=sys.stderr,
        )
        return 4

    for sid in sorted(expected_keys):
        entry = manifest["series"][sid]
        fpath = RAW_DIR / f"{sid}.csv"
        if not fpath.is_file():
            print(f"FAIL: {sid}.csv is not a regular file", file=sys.stderr)
            return 5
        expected_rel = f"data/raw/{sid}.csv"
        if entry.get("file") != expected_rel:
            print(f"FAIL: {sid}: manifest file path {entry.get('file')!r} != {expected_rel!r}", file=sys.stderr)
            return 5
        try:
            actual = inspect_csv(fpath, sid)
        except Exception as exc:
            print(f"FAIL: {sid}: CSV validation error: {exc}", file=sys.stderr)
            return 5
        if actual["sha256"] != entry.get("sha256"):
            print(
                f"FAIL: {sid}: sha256 mismatch (disk={actual['sha256']}, manifest={entry.get('sha256')})",
                file=sys.stderr,
            )
            return 6
        if actual["bytes"] != entry.get("bytes"):
            print(
                f"FAIL: {sid}: byte count mismatch (disk={actual['bytes']}, manifest={entry.get('bytes')})",
                file=sys.stderr,
            )
            return 6
        if actual["valid_rows"] != entry.get("valid_rows"):
            print(
                f"FAIL: {sid}: valid_rows mismatch (disk={actual['valid_rows']}, manifest={entry.get('valid_rows')})",
                file=sys.stderr,
            )
            return 6

    print(f"PASS: verified exact set of {len(expected_keys)} pinned FRED CSV files against data/manifest.json")
    return 0


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch or verify pinned FRED credit & yield curve datasets.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--download", action="store_true", help="Download missing FRED CSVs and write data/manifest.json")
    mode.add_argument("--refresh", action="store_true", help="Force re-download all 25 FRED CSVs and rewrite data/manifest.json")
    mode.add_argument("--verify", action="store_true", help="Read-only fail-closed verification of exact file set and SHA-256")
    args = parser.parse_args(argv)

    if args.verify:
        return do_verify()
    return do_fetch(force=bool(args.refresh))


if __name__ == "__main__":
    raise SystemExit(main())
