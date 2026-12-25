#!/usr/bin/env python3
"""Fetch and verify pinned FRED Treasury H.15 and ICE BofA OAS credit data.

All 22 actively used series are fetched directly from Federal Reserve Economic
Data (FRED) public CSV endpoints and pinned by SHA-256 in data/manifest.json:
- 9 public-domain Federal Reserve Board H.15 Treasury Constant Maturity series
  (tracked in git under data/raw/DGS*.csv).
- 13 ICE BofA US Corporate & High-Yield OAS series (NOT redistributed in git;
  gitignored and fetched locally on demand by the user via `--download`).

Provenance rules:
- `--verify` is strictly read-only and fail-closed on the exact 22-file set,
  SHA-256 digests, byte sizes, row counts, URLs, date bounds, and last values.
- `--download` downloads missing CSVs and verifies all 22 files against the
  committed `data/manifest.json` WITHOUT resetting/overwriting manifest hashes.
- `--repin` (optionally with `--refresh`) explicitly regenerates `data/manifest.json`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"
MANIFEST_PATH = REPO_ROOT / "data" / "manifest.json"
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"

# Exact expected set of 22 actively used FRED series (9 H.15 Treasury + 13 ICE BofA OAS)
EXPECTED_SERIES: dict[str, dict[str, object]] = {
    # Federal Reserve Board H.15 Treasury Constant Maturity Discount Curve (9 series)
    "DGS1MO": {"group": "discount", "tenor_years": 1.0 / 12.0, "unit": "percent", "desc": "1-Month Treasury Constant Maturity Rate"},
    "DGS3MO": {"group": "discount", "tenor_years": 0.25, "unit": "percent", "desc": "3-Month Treasury Constant Maturity Rate"},
    "DGS6MO": {"group": "discount", "tenor_years": 0.50, "unit": "percent", "desc": "6-Month Treasury Constant Maturity Rate"},
    "DGS1": {"group": "discount", "tenor_years": 1.0, "unit": "percent", "desc": "1-Year Treasury Constant Maturity Rate"},
    "DGS2": {"group": "discount", "tenor_years": 2.0, "unit": "percent", "desc": "2-Year Treasury Constant Maturity Rate"},
    "DGS3": {"group": "discount", "tenor_years": 3.0, "unit": "percent", "desc": "3-Year Treasury Constant Maturity Rate"},
    "DGS5": {"group": "discount", "tenor_years": 5.0, "unit": "percent", "desc": "5-Year Treasury Constant Maturity Rate"},
    "DGS7": {"group": "discount", "tenor_years": 7.0, "unit": "percent", "desc": "7-Year Treasury Constant Maturity Rate"},
    "DGS10": {"group": "discount", "tenor_years": 10.0, "unit": "percent", "desc": "10-Year Treasury Constant Maturity Rate"},
    # ICE BofA US Corporate & High-Yield Option-Adjusted Spreads by Rating Tier (7 series, not redistributed in git)
    "BAMLC0A1CAAA": {"group": "oas_rating", "rating": "AAA", "coupon_bps": 100.0, "unit": "percent", "desc": "ICE BofA AAA US Corporate Index OAS"},
    "BAMLC0A2CAA": {"group": "oas_rating", "rating": "AA", "coupon_bps": 100.0, "unit": "percent", "desc": "ICE BofA AA US Corporate Index OAS"},
    "BAMLC0A3CA": {"group": "oas_rating", "rating": "A", "coupon_bps": 100.0, "unit": "percent", "desc": "ICE BofA Single-A US Corporate Index OAS"},
    "BAMLC0A4CBBB": {"group": "oas_rating", "rating": "BBB", "coupon_bps": 100.0, "unit": "percent", "desc": "ICE BofA BBB US Corporate Index OAS"},
    "BAMLH0A1HYBB": {"group": "oas_rating", "rating": "BB", "coupon_bps": 500.0, "unit": "percent", "desc": "ICE BofA BB US High Yield Index OAS"},
    "BAMLH0A2HYB": {"group": "oas_rating", "rating": "B", "coupon_bps": 500.0, "unit": "percent", "desc": "ICE BofA Single-B US High Yield Index OAS"},
    "BAMLH0A3HYC": {"group": "oas_rating", "rating": "CCC", "coupon_bps": 500.0, "unit": "percent", "desc": "ICE BofA CCC & Lower US High Yield Index OAS"},
    # ICE BofA US Corporate OAS Maturity Buckets (6 series, not redistributed in git)
    "BAMLC1A0C13Y": {"group": "oas_maturity", "bucket": "1-3Y", "mid_years": 2.0, "unit": "percent", "desc": "ICE BofA 1-3 Year US Corporate Index OAS"},
    "BAMLC2A0C35Y": {"group": "oas_maturity", "bucket": "3-5Y", "mid_years": 4.0, "unit": "percent", "desc": "ICE BofA 3-5 Year US Corporate Index OAS"},
    "BAMLC3A0C57Y": {"group": "oas_maturity", "bucket": "5-7Y", "mid_years": 6.0, "unit": "percent", "desc": "ICE BofA 5-7 Year US Corporate Index OAS"},
    "BAMLC4A0C710Y": {"group": "oas_maturity", "bucket": "7-10Y", "mid_years": 8.5, "unit": "percent", "desc": "ICE BofA 7-10 Year US Corporate Index OAS"},
    "BAMLC7A0C1015Y": {"group": "oas_maturity", "bucket": "10-15Y", "mid_years": 12.5, "unit": "percent", "desc": "ICE BofA 10-15 Year US Corporate Index OAS"},
    "BAMLC8A0C15PY": {"group": "oas_maturity", "bucket": "15Y+", "mid_years": 20.0, "unit": "percent", "desc": "ICE BofA 15+ Year US Corporate Index OAS"},
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def inspect_csv(path: Path, series_id: str) -> dict[str, object]:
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


def download_one(
    series_id: str,
    dest: Path,
    force: bool,
    cosd: str | None = None,
    coed: str | None = None,
) -> tuple[str, int]:
    if dest.exists() and not force:
        return series_id, dest.stat().st_size
    url = FRED_CSV_URL.format(series_id=series_id)
    if cosd:
        url += f"&cosd={cosd}"
    if coed:
        url += f"&coed={coed}"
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


def write_manifest() -> int:
    series_meta: dict[str, dict[str, object]] = {}
    for sid in sorted(EXPECTED_SERIES):
        fpath = RAW_DIR / f"{sid}.csv"
        if not fpath.is_file():
            print(f"ERROR: cannot repin manifest; missing {fpath}", file=sys.stderr)
            return 2
        series_meta[sid] = inspect_csv(fpath, sid)

    manifest = {
        "schema_version": 1,
        "fetched_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),  # noqa: UP017
        "source": (
            "Federal Reserve Economic Data (FRED): 9 Board of Governors H.15 Treasury CMT series "
            "(public domain, tracked in git) and 13 ICE Data Indices LLC BofA US Corporate & High Yield OAS series "
            "(not redistributed in git; fetched locally by the user on demand via fetch_data.py --download)."
        ),
        "proxy_disclosure": (
            "FRED ICE BofA US Corporate & High Yield OAS rating and maturity-bucket term structures "
            "are mapped transparently into 1Y/3Y/5Y/7Y/10Y IMM par-spread curve quotes "
            "(100 bp IG / 500 bp HY standard coupons, 40% recovery baseline + 20%/60% sensitivity). "
            "Raw ICE BofA CSVs and daily ICE spread histories are NOT redistributed in this repository; "
            "run `python3 scripts/fetch_data.py --download` to fetch and SHA-256-verify them locally from FRED. "
            "Four locally constructed internal analytic validation fixtures verified against 70-digit mpmath "
            "are included alongside the empirical panel."
        ),
        "series_count": len(series_meta),
        "series": series_meta,
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[manifest] wrote {MANIFEST_PATH.relative_to(REPO_ROOT)} ({len(series_meta)} series)")
    return 0


def do_fetch(force: bool, repin: bool) -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if force and repin:
        expected_names = {f"{sid}.csv" for sid in EXPECTED_SERIES}
        for p in RAW_DIR.iterdir():
            if p.name not in expected_names:
                p.unlink()

    # When reproducing committed pins (not --repin), request the exact pinned FRED date window
    # via cosd/coed so SHA-256 verification remains reproducible after new daily FRED releases.
    pinned_bounds: dict[str, tuple[str | None, str | None]] = {}
    if not repin and MANIFEST_PATH.is_file():
        try:
            manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            series_obj = manifest.get("series", {})
            if isinstance(series_obj, dict):
                for sid, entry in series_obj.items():
                    if isinstance(entry, dict):
                        cosd = entry.get("first_valid_date")
                        coed = entry.get("last_valid_date")
                        pinned_bounds[sid] = (
                            cosd if isinstance(cosd, str) else None,
                            coed if isinstance(coed, str) else None,
                        )
        except Exception:  # noqa: BLE001
            pinned_bounds = {}

    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {
            pool.submit(
                download_one,
                sid,
                RAW_DIR / f"{sid}.csv",
                force,
                *pinned_bounds.get(sid, (None, None)),
            ): sid
            for sid in EXPECTED_SERIES
        }
        for fut in as_completed(futs):
            sid = futs[fut]
            try:
                _, nbytes = fut.result()
                print(f"[fetch] {sid:<16} {nbytes:>10,} bytes")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{sid}: {exc}")

    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1

    if repin:
        return write_manifest()

    if not MANIFEST_PATH.is_file():
        print("FAIL: data/manifest.json missing (pass --repin explicitly to initialize it)", file=sys.stderr)
        return 2
    # Fail-closed verification against committed manifest pins without resetting tampered hashes
    return do_verify()


def do_verify() -> int:
    """Strictly read-only fail-closed verification of exact file set, hashes, URLs, and metadata."""
    if not MANIFEST_PATH.is_file():
        print("FAIL: data/manifest.json missing", file=sys.stderr)
        return 2
    if not RAW_DIR.is_dir():
        print("FAIL: data/raw directory missing", file=sys.stderr)
        return 2

    try:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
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
        expected_url = FRED_CSV_URL.format(series_id=sid)
        if entry.get("file") != expected_rel:
            print(f"FAIL: {sid}: manifest file path {entry.get('file')!r} != {expected_rel!r}", file=sys.stderr)
            return 5
        if entry.get("url") != expected_url:
            print(f"FAIL: {sid}: manifest url {entry.get('url')!r} != {expected_url!r}", file=sys.stderr)
            return 5
        for meta_key, meta_val in EXPECTED_SERIES[sid].items():
            if entry.get(meta_key) != meta_val:
                print(
                    f"FAIL: {sid}: manifest metadata {meta_key}={entry.get(meta_key)!r} != {meta_val!r}",
                    file=sys.stderr,
                )
                return 5
        try:
            actual = inspect_csv(fpath, sid)
        except Exception as exc:  # noqa: BLE001
            print(f"FAIL: {sid}: CSV validation error: {exc}", file=sys.stderr)
            return 5
        if actual["sha256"] != entry.get("sha256"):
            print(
                f"FAIL: {sid}: sha256 mismatch (disk={actual['sha256']}, manifest={entry.get('sha256')})",
                file=sys.stderr,
            )
            return 6
        for int_key in ("bytes", "total_rows", "valid_rows"):
            if actual[int_key] != entry.get(int_key):
                print(
                    f"FAIL: {sid}: {int_key} mismatch (disk={actual[int_key]}, manifest={entry.get(int_key)})",
                    file=sys.stderr,
                )
                return 6
        for str_key in ("first_valid_date", "last_valid_date"):
            if actual[str_key] != entry.get(str_key):
                print(
                    f"FAIL: {sid}: {str_key} mismatch (disk={actual[str_key]!r}, manifest={entry.get(str_key)!r})",
                    file=sys.stderr,
                )
                return 6
        ev = entry.get("last_valid_value")
        if not isinstance(ev, (int, float)) or abs(float(actual["last_valid_value"]) - float(ev)) > 1e-12:
            print(
                f"FAIL: {sid}: last_valid_value mismatch (disk={actual['last_valid_value']}, manifest={ev})",
                file=sys.stderr,
            )
            return 6

    print(f"PASS: verified exact set of {len(expected_keys)} pinned FRED CSV files against data/manifest.json")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch or verify pinned FRED credit & yield curve datasets.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--download",
        action="store_true",
        help="Download missing FRED CSVs and verify against committed data/manifest.json without resetting pins",
    )
    mode.add_argument(
        "--refresh",
        action="store_true",
        help="Force re-download all 22 FRED CSVs (requires --repin to rewrite data/manifest.json)",
    )
    mode.add_argument(
        "--verify",
        action="store_true",
        help="Read-only fail-closed verification of exact 22-file set, SHA-256, URLs, and metadata",
    )
    parser.add_argument(
        "--repin",
        action="store_true",
        help="Explicitly regenerate data/manifest.json from disk CSVs (only valid with --download or --refresh)",
    )
    args = parser.parse_args(argv)

    if args.verify:
        if args.repin:
            parser.error("--repin cannot be combined with --verify")
        return do_verify()
    return do_fetch(force=bool(args.refresh), repin=bool(args.repin))


if __name__ == "__main__":
    raise SystemExit(main())
