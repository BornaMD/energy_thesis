from __future__ import annotations

import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import pandas as pd
from entsoe import EntsoePandasClient


# =========================
# CONFIG
# =========================
API_KEY = "2f90eb2a-231b-46e9-8e5c-943f232154cb"
COUNTRY_CODE = "NL"
TIMEZONE = "Europe/Brussels"

START = pd.Timestamp("2021-01-01", tz=TIMEZONE)
END = pd.Timestamp("2026-01-01", tz=TIMEZONE)

CHUNK_DAYS = 7          # try 30 first; reduce to 7 if endpoint is unstable
MAX_REQUEST_DAYS = 365   # enforce at most 1 year of data per request
MAX_WORKERS = 2          # start conservative
MAX_RETRIES = 5
RETRY_SLEEP_BASE = 2.0   # exponential backoff base seconds
RETRY_JITTER_FACTOR = 0.25  # add up to 25% random jitter to spread retries
STANDARD_SLEEP = 60.0      # sleep between requests to avoid hitting rate limits in seconds

OUTPUT_DIR = Path("data/raw")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MONTHLY_OUTPUT_DIR = OUTPUT_DIR / "monthly_combined"
MONTHLY_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Pick one endpoint function here:
# Example: Dutch day-ahead prices
ENDPOINT_NAME = "query_day_ahead_prices"

PRICE_ENDPOINTS = [
    "query_day_ahead_prices",
]

PARTNER_COUNTRIES = ["BE", "DE", "DK", "GB", "NO"]
FILE_PREFIX = "entsoe"

ENDPOINTS_BY_CATEGORY: dict[str, list[str]] = {
    "Load": [
        "query_load",
    ],
    "Generation": [
        "query_generation",
        "query_generation_forecast",
    ],
    "Cross-border / Exchange / Transfer": [
        "query_import",
        "query_crossborder_flows",
        "query_scheduled_exchanges",
    ],
    "Outages / Unavailability": [
        "query_unavailability_transmission",
    ],
    "Balancing / Reserve / Imbalance": [
        "query_activated_balancing_energy",
        "query_contracted_reserve_amount",
        "query_current_balancing_state",
        "query_imbalance_volumes",
    ],
    "Prices": [
        *PRICE_ENDPOINTS,
    ],
}

# Endpoints where ENTSO-E client expects a country_code_to parameter.
BILATERAL_ENDPOINTS = {
    "query_crossborder_flows",
    "query_scheduled_exchanges",
    "query_unavailability_transmission",
}

# Optional per-endpoint kwargs. Add overrides here if any endpoint needs extra filters.
ENDPOINT_EXTRA_KWARGS: dict[str, dict[str, Any]] = {}

STOP_REQUESTS = threading.Event()


# =========================
# HELPERS
# =========================
@dataclass(frozen=True)
class Chunk:
    start: pd.Timestamp
    end: pd.Timestamp
    idx: int


@dataclass(frozen=True)
class RequestTask:
    endpoint_name: str
    chunk: Chunk
    country_code_to: str | None = None
    extra_kwargs: dict[str, Any] = field(default_factory=dict)


def make_chunks(start: pd.Timestamp, end: pd.Timestamp, chunk_days: int) -> list[Chunk]:
    chunk_days = min(chunk_days, MAX_REQUEST_DAYS)
    chunks: list[Chunk] = []
    current = start
    idx = 0

    while current < end:
        nxt = min(current + pd.Timedelta(days=chunk_days), end)
        chunks.append(Chunk(start=current, end=nxt, idx=idx))
        current = nxt
        idx += 1

    return chunks


def build_client() -> EntsoePandasClient:
    return EntsoePandasClient(api_key=API_KEY)


def iter_months(start: pd.Timestamp, end: pd.Timestamp) -> Iterator[tuple[pd.Timestamp, pd.Timestamp]]:
    current = start.normalize().replace(day=1)
    if current.tzinfo is None:
        current = current.tz_localize(TIMEZONE)

    while current < end:
        nxt = current + pd.offsets.MonthBegin(1)
        month_start = max(current, start)
        month_end = min(nxt, end)
        if month_start < month_end:
            yield month_start, month_end
        current = nxt


def get_month_key(ts: pd.Timestamp) -> str:
    return ts.strftime("%Y-%m")


def monthly_csv_path(month_key: str) -> Path:
    return MONTHLY_OUTPUT_DIR / f"{FILE_PREFIX}_{COUNTRY_CODE}_{month_key}.csv"


def expected_endpoints() -> set[str]:
    all_endpoints: set[str] = set()
    for endpoints in ENDPOINTS_BY_CATEGORY.values():
        all_endpoints.update(endpoints)
    return all_endpoints


def build_tasks(chunks: list[Chunk]) -> list[RequestTask]:
    tasks: list[RequestTask] = []

    for endpoints in ENDPOINTS_BY_CATEGORY.values():
        for endpoint in endpoints:
            endpoint_extra = ENDPOINT_EXTRA_KWARGS.get(endpoint, {})

            if endpoint in BILATERAL_ENDPOINTS:
                for country_to in PARTNER_COUNTRIES:
                    if country_to == COUNTRY_CODE:
                        continue
                    for chunk in chunks:
                        tasks.append(
                            RequestTask(
                                endpoint_name=endpoint,
                                chunk=chunk,
                                country_code_to=country_to,
                                extra_kwargs=dict(endpoint_extra),
                            )
                        )
            else:
                for chunk in chunks:
                    tasks.append(
                        RequestTask(
                            endpoint_name=endpoint,
                            chunk=chunk,
                            extra_kwargs=dict(endpoint_extra),
                        )
                    )

    return tasks


def fetch_task(task: RequestTask) -> pd.DataFrame:
    """
    Fetch one endpoint/chunk request with retries.
    """
    client = build_client()
    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):
        if STOP_REQUESTS.is_set():
            raise RuntimeError(
                f"Stopped by user before request endpoint={task.endpoint_name} "
                f"chunk={task.chunk.idx}."
            )

        try:
            func = getattr(client, task.endpoint_name)

            kwargs: dict[str, Any] = {
                "start": task.chunk.start,
                "end": task.chunk.end,
            }
            if task.endpoint_name in BILATERAL_ENDPOINTS:
                kwargs["country_code_from"] = COUNTRY_CODE
                if task.country_code_to:
                    kwargs["country_code_to"] = task.country_code_to
            else:
                kwargs["country_code"] = COUNTRY_CODE
            kwargs.update(task.extra_kwargs)

            result = func(**kwargs)

            if result is None or len(result) == 0:
                return pd.DataFrame()

            if isinstance(result, pd.Series):
                result = result.to_frame(name="value")
            elif not isinstance(result, pd.DataFrame):
                raise TypeError(
                    f"Expected Series or DataFrame, got {type(result).__name__}"
                )

            result = result.sort_index()
            return result

        except Exception as e:
            last_error = e
            if STOP_REQUESTS.is_set():
                raise RuntimeError(
                    f"Stopped by user while handling endpoint={task.endpoint_name} "
                    f"chunk={task.chunk.idx}."
                ) from e

            sleep_s = RETRY_SLEEP_BASE * (2 ** (attempt - 1))
            jitter_s = random.uniform(0, sleep_s * RETRY_JITTER_FACTOR)
            total_sleep_s = sleep_s + jitter_s
            print(
                f"[retry] endpoint={task.endpoint_name} "
                f"chunk={task.chunk.idx} "
                f"{task.chunk.start} -> {task.chunk.end} "
                f"country_to={task.country_code_to or '-'} "
                f"attempt={attempt}/{MAX_RETRIES} "
                f"sleep={total_sleep_s:.2f}s "
                f"error={type(e).__name__}: {e}"
            )

            # Wait in an interruptible way so Ctrl+C can stop retries quickly.
            if STOP_REQUESTS.wait(total_sleep_s):
                raise RuntimeError(
                    f"Stopped by user during backoff for endpoint={task.endpoint_name} "
                    f"chunk={task.chunk.idx}."
                )

    raise RuntimeError(
        f"Failed endpoint={task.endpoint_name} chunk={task.chunk.idx} "
        f"({task.chunk.start} -> {task.chunk.end}) after "
        f"{MAX_RETRIES} retries. Last error: {last_error}"
    )


def _flatten_column_name(name: Any) -> str:
    if isinstance(name, tuple):
        return "__".join(str(part) for part in name if part is not None and part != "")
    return str(name)


def task_output_path(task: RequestTask) -> Path:
    partner = task.country_code_to or "domestic"
    chunk_start_tag = task.chunk.start.strftime("%Y%m%d")
    chunk_end_tag = task.chunk.end.strftime("%Y%m%d")
    return (
        OUTPUT_DIR
        / f"{FILE_PREFIX}_{task.endpoint_name}_{COUNTRY_CODE}_{partner}_{chunk_start_tag}_{chunk_end_tag}.parquet"
    )


def save_task(result: pd.DataFrame, task: RequestTask) -> Path:
    df = result.reset_index()
    df.columns = [_flatten_column_name(col) for col in df.columns]

    if not df.empty:
        first_col = df.columns[0]
        if first_col != "timestamp":
            df = df.rename(columns={first_col: "timestamp"})

    df["endpoint"] = task.endpoint_name
    df["country_code"] = COUNTRY_CODE
    df["country_code_to"] = task.country_code_to
    df["chunk_idx"] = task.chunk.idx
    df["chunk_start"] = task.chunk.start
    df["chunk_end"] = task.chunk.end

    out_path = task_output_path(task)
    df.to_parquet(out_path, index=False)
    return out_path


def validate_monthly_file(month_key: str, verbose: bool = True) -> bool:
    path = monthly_csv_path(month_key)

    if not path.exists():
        if verbose:
            print(f"[validate:{month_key}] missing file: {path.name}")
        return False

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        if verbose:
            print(f"[validate:{month_key}] could not read CSV: {exc}")
        return False

    if df.empty:
        if verbose:
            print(f"[validate:{month_key}] file is empty")
        return False

    required_cols = {"timestamp", "endpoint", "country_code"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        if verbose:
            print(f"[validate:{month_key}] missing required columns: {sorted(missing_cols)}")
        return False

    endpoints_in_file = set(df["endpoint"].dropna().astype(str).unique())
    missing_endpoints = expected_endpoints() - endpoints_in_file
    if missing_endpoints:
        if verbose:
            print(f"[validate:{month_key}] missing endpoints: {sorted(missing_endpoints)}")
        return False

    expected_partners = set(PARTNER_COUNTRIES) - {COUNTRY_CODE}
    if "country_code_to" not in df.columns:
        if BILATERAL_ENDPOINTS:
            if verbose:
                print(f"[validate:{month_key}] missing column: country_code_to")
            return False
    else:
        for endpoint in BILATERAL_ENDPOINTS:
            endpoint_rows = df[df["endpoint"] == endpoint]
            if endpoint_rows.empty:
                if verbose:
                    print(f"[validate:{month_key}] no rows for bilateral endpoint: {endpoint}")
                return False
            partner_values = set(
                endpoint_rows["country_code_to"].dropna().astype(str).unique()
            )
            missing_partners = expected_partners - partner_values
            if missing_partners:
                if verbose:
                    print(
                        f"[validate:{month_key}] endpoint={endpoint} missing partners: "
                        f"{sorted(missing_partners)}"
                    )
                return False

    if verbose:
        print(
            f"[validate:{month_key}] complete: rows={len(df)} "
            f"endpoints={len(endpoints_in_file)}"
        )
    return True


def find_latest_complete_month(month_keys: list[str]) -> str | None:
    existing_keys = [key for key in month_keys if monthly_csv_path(key).exists()]
    if not existing_keys:
        print("[resume] No existing monthly CSV files found.")
        return None

    print(f"[resume] Checking completeness backward from: {existing_keys[-1]}")
    for month_key in reversed(existing_keys):
        print(f"[resume] validating {month_key} ...")
        if validate_monthly_file(month_key, verbose=True):
            print(f"[resume] latest complete month found: {month_key}")
            return month_key

    print("[resume] No complete monthly CSV found after backward validation.")
    return None


def write_monthly_csv_from_tasks(
    month_key: str,
    month_start: pd.Timestamp,
    month_end: pd.Timestamp,
    tasks: list[RequestTask],
) -> bool:
    paths = [task_output_path(task) for task in tasks if task_output_path(task).exists()]
    if not paths:
        print(f"[month {month_key}] no parquet files found for monthly combine")
        return False

    dfs = [pd.read_parquet(path) for path in paths]
    combined_df = pd.concat(dfs, ignore_index=True)
    if "timestamp" not in combined_df.columns:
        print(f"[month {month_key}] missing timestamp column in combined parquet data")
        return False

    combined_df["timestamp"] = pd.to_datetime(combined_df["timestamp"], errors="coerce")
    combined_df = combined_df[combined_df["timestamp"].notna()]

    in_month = (combined_df["timestamp"] >= month_start) & (combined_df["timestamp"] < month_end)
    month_df = combined_df[in_month].copy()

    if month_df.empty:
        print(f"[month {month_key}] no valid rows in month window after filtering")
        return False

    month_df = month_df.drop_duplicates()
    sort_cols = [
        col for col in ["timestamp", "endpoint", "country_code_to", "chunk_idx"]
        if col in month_df.columns
    ]
    if sort_cols:
        month_df = month_df.sort_values(sort_cols)

    out_path = monthly_csv_path(month_key)
    month_df.to_csv(out_path, index=False)
    print(f"[month {month_key}] wrote monthly CSV: {out_path.name} rows={len(month_df)}")
    return True


def load_all_saved_chunks() -> pd.DataFrame:
    files = sorted(OUTPUT_DIR.glob(f"{FILE_PREFIX}_*.parquet"))
    if not files:
        raise FileNotFoundError("No chunk files found.")

    dfs = [pd.read_parquet(f) for f in files]
    df = pd.concat(dfs, ignore_index=True)

    sort_cols = [col for col in ["endpoint", "country_code_to", "timestamp"] if col in df.columns]
    if sort_cols:
        df = df.sort_values(sort_cols)

    return df


# =========================
# MAIN
# =========================
def _format_progress_bar(completed: int, total: int, bar_width: int = 20) -> str:
    """
    Format a simple text progress bar.
    """
    if total == 0:
        pct = 0.0
        filled = 0
    else:
        pct = (completed / total) * 100.0
        filled = int((completed / total) * bar_width)
    bar = "#" * filled + "-" * (bar_width - filled)
    return f"[{bar}] {pct:.1f}% ({completed}/{total})"


def _format_eta(elapsed_seconds: float, completed: int, total: int) -> str:
    """
    Estimate remaining time from average task duration so far.
    """
    if completed <= 0 or total <= completed:
        return "ETA: --:--:--"

    rate = elapsed_seconds / completed
    remaining_seconds = rate * (total - completed)
    hours, remainder = divmod(int(max(0.0, remaining_seconds)), 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"ETA: {hours:02d}:{minutes:02d}:{seconds:02d}"


def process_single_month(month_start: pd.Timestamp, month_end: pd.Timestamp) -> bool:
    month_key = get_month_key(month_start)
    print(f"\n[month {month_key}] processing {month_start.date()} -> {month_end.date()}")

    chunks = make_chunks(month_start, month_end, CHUNK_DAYS)
    tasks = build_tasks(chunks)
    pending_tasks = [task for task in tasks if not task_output_path(task).exists()]
    skipped_tasks = len(tasks) - len(pending_tasks)

    print(f"[month {month_key}] total tasks={len(tasks)}")
    print(f"[month {month_key}] existing parquet tasks={skipped_tasks}")
    print(f"[month {month_key}] pending downloads={len(pending_tasks)}")

    succeeded = 0
    failed = 0
    run_started_at = time.monotonic()

    if pending_tasks:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            future_to_task = {
                executor.submit(fetch_task, task): task
                for task in pending_tasks
            }

            try:
                for future in as_completed(future_to_task):
                    task = future_to_task[future]
                    try:
                        result = future.result()
                        save_task(result, task)
                        succeeded += 1
                        elapsed_seconds = time.monotonic() - run_started_at
                        completed = succeeded + failed
                        progress = _format_progress_bar(completed, len(pending_tasks))
                        eta_text = _format_eta(elapsed_seconds, completed, len(pending_tasks))
                        print(
                            f"[month {month_key}] {progress} | {eta_text} | [ok] "
                            f"{task.endpoint_name} {task.country_code_to or 'domestic'} "
                            f"chunk={task.chunk.idx} rows={len(result)}"
                        )
                    except Exception as exc:
                        failed += 1
                        elapsed_seconds = time.monotonic() - run_started_at
                        completed = succeeded + failed
                        progress = _format_progress_bar(completed, len(pending_tasks))
                        eta_text = _format_eta(elapsed_seconds, completed, len(pending_tasks))
                        print(
                            f"[month {month_key}] {progress} | {eta_text} | [fail] "
                            f"{task.endpoint_name} {task.country_code_to or 'domestic'} "
                            f"chunk={task.chunk.idx} error={type(exc).__name__}: {str(exc)[:80]}"
                        )
            except KeyboardInterrupt:
                STOP_REQUESTS.set()
                print("\n[stop] Ctrl+C received. Cancelling pending requests...")
                for future in future_to_task:
                    future.cancel()
                executor.shutdown(wait=False, cancel_futures=True)
                return False

    print(
        f"[month {month_key}] summary: newly_downloaded={succeeded} failed={failed} "
        f"pre_existing={skipped_tasks}"
    )

    missing_after_download = [task for task in tasks if not task_output_path(task).exists()]
    if missing_after_download:
        print(
            f"[month {month_key}] incomplete: {len(missing_after_download)} task parquet files are missing"
        )
        return False

    if not write_monthly_csv_from_tasks(month_key, month_start, month_end, tasks):
        return False

    is_complete = validate_monthly_file(month_key, verbose=True)
    if not is_complete:
        print(f"[month {month_key}] monthly CSV failed completeness validation")
        return False

    print(f"[month {month_key}] complete and validated")
    return True


def main() -> None:
    months = list(iter_months(START, END))
    month_keys = [get_month_key(month_start) for month_start, _ in months]

    latest_complete = find_latest_complete_month(month_keys)
    if latest_complete is None:
        start_index = 0
        print(f"[resume] Starting from first configured month: {month_keys[0]}")
    else:
        start_index = month_keys.index(latest_complete) + 1
        if start_index >= len(months):
            print("[resume] All months are already complete. Nothing to download.")
        else:
            print(f"[resume] Starting from next month: {month_keys[start_index]}")

    total_months = len(months)
    for idx in range(start_index, total_months):
        if STOP_REQUESTS.is_set():
            break

        month_start, month_end = months[idx]
        month_key = month_keys[idx]

        # Skip already-complete months encountered during forward processing.
        if validate_monthly_file(month_key, verbose=False):
            print(f"[month {month_key}] skipped (already complete)")
            continue

        month_ok = process_single_month(month_start, month_end)
        if not month_ok:
            print(f"[month {month_key}] marked incomplete; continuing to next month")

    if STOP_REQUESTS.is_set():
        print("[stop] Interrupted by user.")

    # Final combined export
    try:
        final_df = load_all_saved_chunks()
        final_path = OUTPUT_DIR / f"{FILE_PREFIX}_{COUNTRY_CODE}_full.csv"
        final_df.to_csv(final_path, index=False)
        print(f"\n[main] Final combined file: {final_path.name} ({len(final_df)} rows)")
    except FileNotFoundError as e:
        print(f"[main] WARNING: Could not create final combined file: {e}")


if __name__ == "__main__":
    main()