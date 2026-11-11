#!/usr/bin/env python3
"""Sequential monthly downloader for Dutch NED solar generation, hourly."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
import math
from pathlib import Path
import sys
import time
from urllib.parse import urljoin, urlsplit

import pandas as pd
import requests

# -------------------------- EDIT YOUR KEY HERE --------------------------
API_KEY = "1e8a897529951a866cd6f161ebc8dcd24bf35c59e59fdefaff506be911aa961f"

# UTC interval starts: include 2016-01-25 00:00 through 2025-12-31 23:00.
START_UTC = "2016-01-25T00:00:00+00:00"
END_UTC = "2026-01-01T00:00:00+00:00"  # Exclusive end.

DATA_DIR = Path(__file__).resolve().parent / "data"
REQUEST_INTERVAL_SECONDS = 2.0
PAGE_SIZE = 200
MAX_ATTEMPTS = 6

ENDPOINT = "https://api.ned.nl/v1/utilizations"
FILTERS = {
    "point": 0,                 # Netherlands
    "type": 2,                  # Solar electricity
    "granularity": 5,           # Hourly
    "granularitytimezone": 1,   # Working NED selection; output is UTC
    "classification": 2,        # Historical/current, not forecast
    "activity": 1,              # Generation
}
COLUMNS = ["solar_ned_mw", "solar_ned_mwh"]


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def server_message(response, key):
    try:
        data = response.json()
        if isinstance(data, dict):
            message = "; ".join(
                str(data[name])
                for name in (
                    "hydra:description",
                    "detail",
                    "message",
                    "title",
                )
                if isinstance(data.get(name), str)
            )
        else:
            message = "Unexpected JSON error response."
    except ValueError:
        message = response.text[:1000]

    return " ".join(
        (message or "No error description.")
        .replace(key, "[REDACTED]")
        .split()
    )[:1000]


def retry_after_seconds(response):
    value = response.headers.get("Retry-After", "")

    if not value:
        return 0.0

    try:
        delay = float(value)
    except ValueError:
        try:
            stamp = parsedate_to_datetime(value)

            if stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=timezone.utc)

            delay = stamp.timestamp() - time.time()
        except (ValueError, TypeError, OverflowError):
            return 0.0

    if not math.isfinite(delay):
        raise RuntimeError(
            "Invalid Retry-After header. Stop and retry later."
        )

    return max(0.0, delay)


class NedClient:
    def __init__(self, key):
        self.key = key
        self.session = requests.Session()
        self.session.headers.update({
            "X-AUTH-TOKEN": key,
            "Accept": "application/ld+json",
        })
        self.last_attempt = time.monotonic()

    def close(self):
        self.session.close()

    def get(self, url, params=None):
        parsed = urlsplit(url)

        if (
            parsed.scheme != "https"
            or parsed.netloc != "api.ned.nl"
            or parsed.path != "/v1/utilizations"
        ):
            raise RuntimeError(
                "Unexpected pagination URL; stopping."
            )

        for attempt in range(MAX_ATTEMPTS):
            # Every attempt, including retries, uses this limiter.
            pause = REQUEST_INTERVAL_SECONDS - (
                time.monotonic() - self.last_attempt
            )
            time.sleep(max(0.0, pause))
            self.last_attempt = time.monotonic()

            try:
                response = self.session.get(
                    url,
                    params=params,
                    timeout=(15, 90),
                    allow_redirects=False,
                )
            except (
                requests.Timeout,
                requests.ConnectionError,
            ):
                if attempt == MAX_ATTEMPTS - 1:
                    raise RuntimeError(
                        "Connection failed after six attempts."
                    ) from None

                delay = min(60, 2 ** (attempt + 1))
                print(
                    f"Connection problem; retrying in {delay}s.",
                    flush=True,
                )
                time.sleep(delay)
                continue

            status = response.status_code

            if status == 200:
                data = response.json()

                if not isinstance(data, dict):
                    raise RuntimeError(
                        "Expected a JSON-LD collection."
                    )

                return data

            if status == 429 or 500 <= status < 600:
                if attempt == MAX_ATTEMPTS - 1:
                    raise RuntimeError(
                        f"HTTP {status} after six attempts: "
                        f"{server_message(response, self.key)}"
                    )

                # On rate limiting, pause for a full five minutes
                # plus a margin, or longer if NED requests it.
                baseline = (
                    310
                    if status == 429
                    else min(60, 2 ** (attempt + 1))
                )

                delay = max(
                    baseline,
                    retry_after_seconds(response),
                )

                print(
                    f"HTTP {status}; waiting {delay:.0f}s "
                    "before retry.",
                    flush=True,
                )
                time.sleep(delay)
                continue

            # Authentication/access errors are reported immediately.
            raise RuntimeError(
                f"HTTP {status}: "
                f"{server_message(response, self.key)}"
            )

        raise RuntimeError("Request failed.")

    def download_month(self, start, end):
        params = dict(
            FILTERS,
            itemsPerPage=PAGE_SIZE,
            page=1,
        )
        params.update({
            "validfrom[after]": start.isoformat(),
            "validfrom[strictly_before]": end.isoformat(),
            "order[validfrom]": "asc",
        })

        url = ENDPOINT
        rows = []
        visited = set()
        total = None
        page_number = 0

        while url:
            signature = (
                url,
                json.dumps(params, sort_keys=True),
            )

            if signature in visited:
                raise RuntimeError(
                    "Repeated pagination link; stopping."
                )

            visited.add(signature)
            page_number += 1

            if page_number > 1000:
                raise RuntimeError(
                    "Unexpectedly many pages in one month."
                )

            data = self.get(url, params)

            members = data.get(
                "hydra:member",
                data.get("member"),
            )

            if (
                not isinstance(members, list)
                or any(
                    not isinstance(row, dict)
                    for row in members
                )
            ):
                raise RuntimeError(
                    "Missing or invalid JSON-LD member list."
                )

            rows.extend(members)

            print(
                f"  Page {page_number}: "
                f"{len(members)} records",
                flush=True,
            )

            reported = data.get(
                "hydra:totalItems",
                data.get("totalItems"),
            )

            if reported is not None:
                reported = int(reported)

                if total is not None and total != reported:
                    raise RuntimeError(
                        "Collection changed during download; "
                        "rerun."
                    )

                total = reported

            view = data.get(
                "hydra:view",
                data.get("view", {}),
            )

            if not isinstance(view, dict):
                raise RuntimeError(
                    "Invalid pagination metadata."
                )

            following = view.get(
                "hydra:next",
                view.get("next"),
            )

            url = (
                urljoin(ENDPOINT, following)
                if following
                else None
            )
            params = None

        if total is not None and len(rows) != total:
            raise RuntimeError(
                "Incomplete pagination: received "
                f"{len(rows)} of {total} records."
            )

        return rows


def timestamp_utc(value):
    stamp = pd.Timestamp(value)

    if pd.isna(stamp) or stamp.tzinfo is None:
        raise RuntimeError(
            "Missing or timezone-naive API timestamp."
        )

    return stamp.tz_convert("UTC")


def prepare_hourly(rows, start, end):
    grid = pd.date_range(
        start,
        end,
        freq="h",
        inclusive="left",
        name="timestamp_utc",
    )

    frame = pd.DataFrame(
        index=grid,
        columns=COLUMNS,
        dtype=float,
    )

    if rows:
        raw = pd.DataFrame(rows)

        required = {
            "validfrom",
            "validto",
            "capacity",
            "volume",
        }

        if not required.issubset(raw.columns):
            raise RuntimeError(
                "API response is missing required data fields."
            )

        # Verify that these are national hourly solar records.
        for field in (
            "point",
            "type",
            "granularity",
            "classification",
            "activity",
        ):
            if field in raw:
                codes = raw[field].map(
                    lambda value: int(
                        str(
                            value.get("@id", value.get("id"))
                            if isinstance(value, dict)
                            else value
                        )
                        .rstrip("/")
                        .rsplit("/", 1)[-1]
                    )
                )

                if not codes.eq(FILTERS[field]).all():
                    raise RuntimeError(
                        f"Unexpected {field} in API response."
                    )

        # Use the explicit offsets in returned timestamps.
        for column in ("validfrom", "validto"):
            raw[column] = pd.to_datetime(
                raw[column].map(timestamp_utc),
                utc=True,
            )

        raw = raw.loc[
            (raw["validfrom"] >= start)
            & (raw["validfrom"] < end)
        ].copy()

        if not raw.empty:
            durations = (
                raw["validto"] - raw["validfrom"]
            )

            if not durations.eq(
                pd.Timedelta(hours=1)
            ).all():
                raise RuntimeError(
                    "Received non-hourly intervals."
                )

            aligned = (
                raw["validfrom"].dt.floor("h")
                == raw["validfrom"]
            )

            if not aligned.all():
                raise RuntimeError(
                    "Received timestamps off the UTC hourly grid."
                )

            for column in ("capacity", "volume"):
                raw[column] = pd.to_numeric(
                    raw[column],
                    errors="raise",
                ).astype(float)

                bad = raw[column].notna() & (
                    (raw[column] < 0)
                    | ~raw[column].map(math.isfinite)
                )

                if bad.any():
                    raise RuntimeError(
                        f"Negative or infinite {column} values."
                    )

            conflicts = raw.groupby("validfrom")[
                ["validto", "capacity", "volume"]
            ].nunique(dropna=False)

            if conflicts.gt(1).any().any():
                raise RuntimeError(
                    "Conflicting duplicate hourly records."
                )

            raw = raw.drop_duplicates(
                "validfrom",
                keep="last",
            )

            # NED capacity is generated kW, NOT installed capacity.
            # NED volume is interval kWh.
            # Divide both by 1000 to obtain MW and MWh.
            frame = (
                raw.set_index("validfrom")[
                    ["capacity", "volume"]
                ]
                .rename(columns={
                    "capacity": "solar_ned_mw",
                    "volume": "solar_ned_mwh",
                })
                .div(1000)
                .reindex(grid)
            )

    # Missing observations remain NaN; never fill them with zero.
    frame["interval_complete"] = (
        frame[COLUMNS].notna().all(axis=1)
    )

    return frame


def main():
    parser = argparse.ArgumentParser(
        description=__doc__
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help=(
            "Download all months again instead "
            "of using cache."
        ),
    )
    args = parser.parse_args()

    # Only use the key entered in this file.
    key = API_KEY.strip()

    if (
        not key
        or key == "PASTE_YOUR_NED_API_KEY_HERE"
    ):
        raise RuntimeError(
            "Enter your NED key in API_KEY "
            "near the top of this file."
        )

    if "\n" in key or "\r" in key:
        raise RuntimeError(
            "The API key must be on one line."
        )

    try:
        import pyarrow
    except ImportError:
        raise RuntimeError(
            "Install dependencies: "
            "pip install pandas requests pyarrow"
        ) from None

    start = timestamp_utc(START_UTC)
    end = timestamp_utc(END_UTC)

    if (
        end <= start
        or start != start.floor("h")
        or end != end.floor("h")
    ):
        raise RuntimeError(
            "Use increasing, hour-aligned UTC date boundaries."
        )

    cache_dir = (
        DATA_DIR / "raw" / "ned_solar_hourly"
    )
    output_dir = DATA_DIR / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)

    client = NedClient(key)
    frames = []
    window = start

    try:
        while window < end:
            window_end = min(
                (
                    window
                    + pd.offsets.MonthBegin(1)
                ).normalize(),
                end,
            )

            name = (
                f"{window:%Y%m%dT%H%M}_"
                f"{window_end:%Y%m%dT%H%M}"
            )

            cache_path = cache_dir / (
                f"ned_solar_hourly_{name}.json"
            )

            query = dict(
                FILTERS,
                start_utc=window.isoformat(),
                end_exclusive_utc=window_end.isoformat(),
            )

            print(
                f"\n{window.isoformat()} "
                f"-> {window_end.isoformat()}",
                flush=True,
            )

            if cache_path.exists() and not args.refresh:
                saved = json.loads(
                    cache_path.read_text(
                        encoding="utf-8"
                    )
                )

                if (
                    saved.get("query") != query
                    or not isinstance(
                        saved.get("records"), list
                    )
                ):
                    raise RuntimeError(
                        f"Invalid cache: {cache_path}. "
                        "Use --refresh."
                    )

                rows = saved["records"]
                monthly = prepare_hourly(
                    rows, window, window_end
                )

                print(
                    "  Reused completed month: "
                    f"{len(rows)} records.",
                    flush=True,
                )
            else:
                # Finish every page before starting the next month.
                rows = client.download_month(
                    window, window_end
                )

                monthly = prepare_hourly(
                    rows, window, window_end
                )

                # Cache only after all pages arrive and validation passes.
                save_json(
                    cache_path,
                    {
                        "query": query,
                        "downloaded_at_utc": (
                            datetime.now(timezone.utc)
                            .isoformat()
                        ),
                        "records": rows,
                    },
                )

            missing = int(
                (~monthly["interval_complete"]).sum()
            )

            print(
                f"  Expected hours: {len(monthly)}; "
                f"missing/incomplete: {missing}",
                flush=True,
            )

            frames.append(monthly)
            window = window_end
    finally:
        client.close()

    combined = pd.concat(frames).sort_index()

    expected = pd.date_range(
        start,
        end,
        freq="h",
        inclusive="left",
        name="timestamp_utc",
    )

    if (
        combined.index.has_duplicates
        or not combined.index.equals(expected)
    ):
        raise RuntimeError(
            "The combined hourly index is not "
            "the expected UTC grid."
        )

    missing = int(
        (~combined["interval_complete"]).sum()
    )

    complete = combined.loc[
        combined["interval_complete"]
    ]

    # For a one-hour interval, MW and MWh should be numerically
    # approximately equal. Allow for source rounding.
    discrepancy = (
        complete["solar_ned_mwh"]
        - complete["solar_ned_mw"]
    ).abs()

    tolerance = (
        0.002
        + 0.005 * complete["solar_ned_mwh"].abs()
    )

    inconsistent = int(
        (discrepancy > tolerance).sum()
    )

    last_hour = end - pd.Timedelta(hours=1)
    stem = (
        f"ned_solar_{start:%Y%m%d}_"
        f"{last_hour:%Y%m%d}_hourly"
    )

    destination = (
        output_dir / f"{stem}.parquet"
    )
    temporary = destination.with_suffix(
        ".parquet.tmp"
    )

    combined.to_parquet(
        temporary,
        engine="pyarrow",
        index=True,
    )
    temporary.replace(destination)

    save_json(
        output_dir / f"{stem}_metadata.json",
        {
            "source": "Nationaal Energie Dashboard",
            "selection": FILTERS,
            "start_inclusive_utc": start.isoformat(),
            "end_exclusive_utc": end.isoformat(),
            "timestamp_convention": "UTC, interval start",
            "units": {
                "solar_ned_mw": "MW",
                "solar_ned_mwh": "MWh",
            },
            "interpretation": (
                "Modelled total Dutch solar generation, "
                "including self-consumption."
            ),
            "expected_hours": len(combined),
            "complete_hours": (
                len(combined) - missing
            ),
            "missing_or_incomplete_hours": missing,
            "power_energy_discrepancies": inconsistent,
            "missing_data_policy": (
                "NaN retained; no interpolation "
                "or zero filling."
            ),
            "cache_policy": (
                "Completed months reused "
                "unless --refresh."
            ),
            "processed_at_utc": (
                datetime.now(timezone.utc).isoformat()
            ),
        },
    )

    print(f"\nSaved: {destination}")
    print(
        f"Hours: {len(combined):,}; "
        f"missing/incomplete: {missing:,}"
    )
    print(
        "Power/energy consistency warnings: "
        f"{inconsistent}"
    )

    if missing or inconsistent:
        print(
            "Inspect the metadata report before "
            "using these data in your model."
        )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(
            "\nStopped. Rerun to resume "
            "from completed months.",
            file=sys.stderr,
        )
        sys.exit(1)
    except (
        RuntimeError,
        ValueError,
        OSError,
        requests.RequestException,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)