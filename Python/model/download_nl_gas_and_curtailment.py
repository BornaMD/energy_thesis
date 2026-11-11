"""Download ENTSO-E context for notebook part 14, without inventing missing data.

Install: python -m pip install pandas pyarrow
Set ENTSOE_API_KEY in your environment, then run from the notebook's model folder:
    python download_nl_part14_data.py --start-year 2024 --end-year 2024
    python download_nl_part14_data.py --start-year 2016 --end-year 2025

IMPORTANT: ENTSO-E alone cannot supply the two verified inputs required by part 14.
* A63/A85 internal redispatch records are NOT a national offshore-curtailment
  dataset. They may involve other generators or load. No matching records
  does not prove zero curtailment.
* The electricity Transparency API has no gas fuel-price history endpoint.
  Electricity generated from gas and electricity prices are not gas fuel prices.
This script downloads the relevant redispatch context for investigation, preserves
raw responses, writes long-form records, and reports both unavailable inputs.
It does NOT create a false curtailed_mwh or gas_eur_mwh_th series.

Monthly requests are cached; use --refresh to request them again. Missing
observations remain missing. Curves, units and revisions are preserved as
published, rather than aggregated into supposed offshore curtailed energy.

If you later obtain validated files, this same script can prepare part 14 inputs:
    python download_nl_part14_data.py --imports-only \
        --gas-input /path/to/verified_gas.parquet
    python download_nl_part14_data.py --imports-only \
        --curtailment-input /path/to/verified_offshore_curtailment.parquet \
        --confirm-offshore-curtailment

Gas input: timezone-aware DatetimeIndex, gas_eur_mwh_th in EUR/MWh thermal.
Curtailment input: timezone-aware hourly DatetimeIndex, curtailed_mwh for each
complete observed hour, with Dutch offshore scope verified by the user/provider.
Event-only records do not establish which other hours had zero curtailment.
The import checks structure, not scientific validity or provider coverage.

Defaults match your inspiration script: data/raw and data/processed relative
to your working directory. Use --raw-dir and --processed-dir if needed.
No downloader execution or ENTSO-E requests were performed during preparation.

Sources:
https://www.entsoe.eu/data/transparency-platform/
https://www.entsoe.eu/Documents/MC%20documents/Transparency%20Platform/Transparency_platform_FAQ.pdf
https://transparency.entsoe.eu/content/static_content/Static%20content/web%20api/Guide.html
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

LOCAL_TZ = "Europe/Amsterdam"
API_URL = "https://web-api.tp.entsoe.eu/api"
NL_EIC = "10YNL----------L"
CURTAILMENT_NAME = "nl_offshore_curtailment_hourly.parquet"
GAS_NAME = "gas_fuel_price_eur_mwh_thermal.parquet"


def atomic_bytes(data: bytes, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    try:
        part.write_bytes(data)
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)


def atomic_json(data: dict, path: Path) -> None:
    atomic_bytes((json.dumps(data, indent=2, allow_nan=False) + "\n").encode(), path)


def atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    try:
        frame.to_parquet(part, engine="pyarrow", index=True)
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)


def month_windows(start_year: int, end_year: int):
    current = pd.Timestamp(f"{start_year}-01-01", tz=LOCAL_TZ)
    end = pd.Timestamp(f"{end_year + 1}-01-01", tz=LOCAL_TZ)
    while current < end:
        right = min(current + pd.DateOffset(months=1), end)
        yield current, right
        current = right


def xml_documents(payload: bytes):
    """Read XML/ZIP in memory; never extract remote archive paths."""
    stream = io.BytesIO(payload)
    if zipfile.is_zipfile(stream):
        with zipfile.ZipFile(stream) as archive:
            names = [n for n in archive.namelist() if n.lower().endswith(".xml")]
            if not names:
                raise ValueError("API ZIP response contains no XML")
            for name in names:
                root = ET.fromstring(archive.read(name))
                for item in root.iter():
                    item.tag = item.tag.split("}")[-1]
                yield root
    else:
        root = ET.fromstring(payload)
        for item in root.iter():
            item.tag = item.tag.split("}")[-1]
        yield root


def response_status(payload: bytes, key: str) -> str:
    documents = list(xml_documents(payload))
    for document in documents:
        if "Acknowledgement" in document.tag:
            message = "; ".join(t.text or "" for t in document.iter("text"))
            message = message.replace(key, "<redacted>") if key else message
            if "no matching data" in message.lower():
                return "no_matching_data"
            raise ValueError("ENTSO-E acknowledgement: " + (message[:600] or document.tag))
        if document.findtext("type") != "A63":
            raise ValueError("Expected an A63 redispatch response; inspect the source")
    return "available"


def request_redispatch(key: str, left, right, timeout: int, pause: float):
    # ENTSO-E FAQ: internal redispatch uses A85, with identical in/out domains.
    params = {
        "securityToken": key, "documentType": "A63", "businessType": "A85",
        "in_Domain": NL_EIC, "out_Domain": NL_EIC,
        "periodStart": left.tz_convert("UTC").strftime("%Y%m%d%H%M"),
        "periodEnd": right.tz_convert("UTC").strftime("%Y%m%d%H%M"),
    }
    req = urllib.request.Request(API_URL + "?" + urllib.parse.urlencode(params),
                                 headers={"User-Agent": "NL-thesis-data-downloader/1.0"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                payload = response.read()
            status = response_status(payload, key)
            time.sleep(pause)
            return payload, status
        except urllib.error.HTTPError as exc:
            body = exc.read()
            if exc.code == 400:
                try:
                    status = response_status(body, key)
                except (ValueError, ET.ParseError):
                    status = None
                if status == "no_matching_data":
                    time.sleep(pause)
                    return body, status
            if exc.code in (429, 500, 502, 503, 504) and attempt < 3:
                time.sleep(min(30, 2 ** (attempt + 1)))
                continue
            # Do not print exc or exc.url: the query URL contains the API key.
            raise RuntimeError(
                f"ENTSO-E HTTP {exc.code} for {left:%Y-%m}. Check API access, "
                "supported parameters and request limits. This is not a "
                "zero-curtailment observation."
            ) from None
        except urllib.error.URLError:
            if attempt < 3:
                time.sleep(min(30, 2 ** (attempt + 1)))
                continue
            raise RuntimeError("ENTSO-E connection failed after four attempts") from None


def leaf_fields(element, excluded=()):
    """Preserve source codes and units, including nested fields."""
    result = {}
    def visit(node, prefix=""):
        for child in node:
            if child.tag in excluded:
                continue
            name = f"{prefix}/{child.tag}" if prefix else child.tag
            if len(child):
                visit(child, name)
            else:
                result.setdefault(name, []).append(child.text or "")
    visit(element)
    return result


def extract_points(payload: bytes, window: str):
    """No block filling, time aggregation, MW-to-MWh conversion or labelling.

    Keeping period/position avoids assuming A03 irregular block points are
    complete uniform intervals. Revisions remain separate for later review.
    """
    records = []
    for document in xml_documents(payload):
        for series in document.findall(".//TimeSeries"):
            fields = json.dumps(leaf_fields(series, excluded=("Period",)), sort_keys=True)
            for period in series.findall("Period"):
                for point in period.findall("Point"):
                    records.append({
                        "source_window": window,
                        "document_id": document.findtext("mRID"),
                        "revision_number": document.findtext("revisionNumber"),
                        "document_created": document.findtext("createdDateTime"),
                        "series_id": series.findtext("mRID"),
                        "period_start_utc": period.findtext("timeInterval/start"),
                        "period_end_utc": period.findtext("timeInterval/end"),
                        "resolution": period.findtext("resolution"),
                        "position": point.findtext("position"),
                        "quantity_as_published": point.findtext("quantity"),
                        "series_fields_json": fields,
                        "point_fields_json": json.dumps(leaf_fields(point), sort_keys=True),
                    })
    return records


def retrieve_context(args, key: str) -> dict:
    cache = args.raw_dir / ".entsoe_part14_cache" / "nl_internal_redispatch"
    all_records, windows = [], []
    for left, right in month_windows(args.start_year, args.end_year):
        stamp = f"{left:%Y-%m}"
        path = cache / f"{stamp}.response"
        if path.exists() and not args.refresh:
            payload = path.read_bytes()
            status = response_status(payload, key)
            print(f"  redispatch {stamp}: cached ({status})", flush=True)
        else:
            print(f"  redispatch {stamp}: requesting...", flush=True)
            payload, status = request_redispatch(key, left, right, args.timeout, args.pause)
            atomic_bytes(payload, path)
        row = {"month_local": stamp, "status": status, "response": str(path),
               "sha256": hashlib.sha256(payload).hexdigest()}
        if status == "available":
            records = extract_points(payload, stamp)
            all_records.extend(records)
            row["point_records"] = len(records)
            if not records:
                row["status"] = "document_without_point_records"
        windows.append(row)
    output = None
    if all_records:
        frame = pd.DataFrame(all_records)
        for col in ("period_start_utc", "period_end_utc", "document_created"):
            frame[col] = pd.to_datetime(frame[col], utc=True, errors="raise")
        # Some documents span multiple monthly requests. Preserve document and
        # revision identity; remove only byte-equivalent extracted point copies.
        subset = [c for c in frame.columns if c != "source_window"]
        frame = frame.drop_duplicates(subset=subset).reset_index(drop=True)
        output = args.processed_dir / (
            f"entsoe_nl_internal_redispatch_{args.start_year}_{args.end_year}_records.parquet")
        atomic_parquet(frame, output)
        print(f"Saved {len(frame):,} source point records: {output}")
    return {"document_type": "A63", "business_type": "A85",
            "output": str(output) if output else None,
            "is_verified_offshore_curtailment": False, "windows": windows,
            "meaning": "Redispatch source records for review, not offshore curtailed MWh."}


def import_input(source: Path, destination: Path, column: str) -> dict:
    frame = pd.read_parquet(source)
    if not isinstance(frame, pd.DataFrame) or column not in frame:
        raise ValueError(f"{source} must contain {column}")
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
        raise ValueError(f"{source} requires a timezone-aware DatetimeIndex")
    if frame.empty or frame.index.has_duplicates or frame.columns.has_duplicates:
        raise ValueError(f"{source} is empty or has duplicate timestamps/columns")
    frame = frame[[column]].copy().sort_index()
    frame.index = frame.index.tz_convert("UTC")
    frame.index.name = "timestamp_utc"
    frame[column] = pd.to_numeric(frame[column], errors="raise")
    values = frame[column].dropna()
    if values.empty or not values.map(math.isfinite).all():
        raise ValueError("Input has no usable values or contains infinity")
    if column == "curtailed_mwh":
        if (values < 0).any():
            raise ValueError("Curtailed MWh cannot be negative")
        if not frame.index.equals(frame.index.floor("h")):
            raise ValueError("Supply validated complete-hour MWh, not partial intervals")
    # No forward-fill, zero-fill or timestamp interpolation on either input.
    atomic_parquet(frame, destination)
    result = {"status": "imported_user_validated_input", "source": str(source.resolve()),
              "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "output": str(destination), "column": column,
              "first_timestamp_utc": str(frame.index.min()),
              "last_timestamp_utc": str(frame.index.max()),
              "observed_values": int(values.size),
              "missing_values": int(frame[column].isna().sum()),
              "note": "Provider scope and units require independent validation; gaps are retained."}
    atomic_json(result, destination.with_suffix(".provenance.json"))
    print(f"Prepared notebook input: {destination}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                    formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start-year", type=int, default=2016)
    parser.add_argument("--end-year", type=int, default=2025)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--pause", type=float, default=0.3)
    parser.add_argument("--imports-only", action="store_true")
    parser.add_argument("--gas-input", type=Path)
    parser.add_argument("--curtailment-input", type=Path)
    parser.add_argument("--confirm-offshore-curtailment", action="store_true")
    args = parser.parse_args()
    if not 2015 <= args.start_year <= args.end_year <= datetime.now().year:
        parser.error("Choose start <= end, from 2015 through the current year")
    if args.timeout <= 0 or args.pause < 0:
        parser.error("Timeout must be positive; pause must be non-negative")
    if args.curtailment_input and not args.confirm_offshore_curtailment:
        parser.error("Review the offshore curtailment source, then pass --confirm-offshore-curtailment")
    if args.imports_only and not (args.gas_input or args.curtailment_input):
        parser.error("--imports-only requires at least one local input")
    key = os.getenv("ENTSOE_API_KEY", "").strip()
    if not args.imports_only and not key:
        parser.error("Set ENTSOE_API_KEY in your environment before downloading")
    print("Redispatch context is not verified offshore curtailment.")
    print("ENTSO-E has no gas fuel-price endpoint; no substitute price is invented.")
    report = {"created_utc": datetime.now(timezone.utc).isoformat(),
              "network_source": "ENTSO-E only",
              "period": f"{args.start_year}_{args.end_year}",
              "gas_input": {"status": "not_created", "reason": "No ENTSO-E gas fuel-price endpoint"},
              "curtailment_input": {"status": "not_created", "reason": "Redispatch is not offshore curtailed MWh"}}
    try:
        if not args.imports_only:
            report["redispatch_context"] = retrieve_context(args, key)
        if args.gas_input:
            report["gas_input"] = import_input(args.gas_input, args.processed_dir / GAS_NAME,
                                               "gas_eur_mwh_th")
        if args.curtailment_input:
            report["curtailment_input"] = import_input(
                args.curtailment_input, args.processed_dir / CURTAILMENT_NAME, "curtailed_mwh")
        report["run_status"] = "finished_with_source_limitations"
    except Exception as exc:
        message = str(exc).replace(key, "<redacted>") if key else str(exc)
        report["run_status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {message}"
        print(report["error"])
    finally:
        report_path = args.processed_dir / "part14_data_availability.json"
        atomic_json(report, report_path)
        print(f"Availability report: {report_path}")
    if report["run_status"] == "failed":
        raise SystemExit(1)
    print("A successful context download does not supply the missing part-14 inputs.")


if __name__ == "__main__":
    main()
