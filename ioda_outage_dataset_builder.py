#!/usr/bin/env python3
"""
IODA Outage Dataset Builder
---------------------------

Pull raw multivariate time-series from CAIDA IODA for a given entity
(ASN, country, region) and label them with IODA outage events.

Usage (example):
    python ioda_outage_dataset_builder.py \
        --entity-type asn --entity-code 3303 \
        --from "2024-06-01T00:00:00Z" --until "2024-06-07T00:00:00Z" \
        --datasource bgp --datasource ping-slash24 --datasource mozilla \
        --max-points 2000 \
        --out data_ioda_asn3303.csv

Notes:
- See https://api.ioda.inetintel.cc.gatech.edu/v2/ for full API docs.
- entityType ∈ {continent, country, region, geoasn, asn}
- Common datasources include: bgp, ping-slash24, merit-nt, mozilla, ping-slash24-loss, ping-slash24-latency, etc.
- Time arguments accept either Unix epoch seconds or ISO-8601 strings (UTC assumed if 'Z' or no offset).

Author: (Your Name)
"""

import argparse
import datetime as dt
import json
import sys
import time
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests


IODA_BASE = "https://api.ioda.inetintel.cc.gatech.edu/v2"


def to_unix_ts(value: str) -> int:
    """
    Convert an input string into Unix epoch seconds.
    Accepts either integer seconds or an ISO 8601 datetime string.
    """
    # If it's already an integer string, just return
    try:
        return int(value)
    except ValueError:
        pass

    # Try parsing ISO-8601
    # Support forms like: 2024-06-01T00:00:00Z, 2024-06-01 00:00:00, etc.
    try:
        # If Z present, strip and treat as UTC
        v = value.strip()
        if v.endswith("Z"):
            v = v[:-1]
            dt_obj = dt.datetime.fromisoformat(v)
            # assume naive datetime in UTC
            return int(dt_obj.replace(tzinfo=dt.timezone.utc).timestamp())
        else:
            # fromisoformat handles many formats; assume UTC if naive
            dt_obj = dt.datetime.fromisoformat(v)
            if dt_obj.tzinfo is None:
                dt_obj = dt_obj.replace(tzinfo=dt.timezone.utc)
            return int(dt_obj.timestamp())
    except Exception as e:
        raise ValueError(f"Could not parse time value '{value}': {e}")


def http_get(url: str, params: Optional[Dict] = None, timeout: int = 30, max_retries: int = 3) -> dict:
    """
    Simple GET with retries; returns JSON-decoded payload.
    Raises on HTTP errors.
    """
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.get(url, params=params, timeout=timeout)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            last_err = e
            if attempt < max_retries:
                time.sleep(1.0 * attempt)  # backoff
            else:
                raise
    # If we exit loop unexpectedly
    raise last_err  # type: ignore


def fetch_ioda_signals_raw(entity_type: str,
                           entity_code: str,
                           start_ts: int,
                           end_ts: int,
                           datasource: Optional[str] = None,
                           max_points: Optional[int] = None) -> pd.DataFrame:
    """
    Fetch raw time-series from IODA.
    Endpoint: /v2/signals/raw/{entityType}/{entityCode}
    Returns a DataFrame with columns: ['ts', 'value', 'datasource']
    """
    url = f"{IODA_BASE}/signals/raw/{entity_type}/{entity_code}"
    params = {"from": start_ts, "until": end_ts}
    if datasource:
        params["datasource"] = datasource
    if max_points is not None:
        params["maxPoints"] = max_points

    data = http_get(url, params=params)

    # Expected structure: {"data": [{"datasource": "...", "series": [{"ts": 123, "value": 0.99}, ...]}]}
    rows = []
    for entry in data.get("data", []):
        ds_name = entry.get("datasource")
        for point in entry.get("series", []):
            rows.append({
                "ts": int(point["ts"]),
                "value": float(point["value"]) if point["value"] is not None else None,
                "datasource": ds_name
            })

    df = pd.DataFrame(rows)
    if not df.empty:
        df["datetime"] = pd.to_datetime(df["ts"], unit="s", utc=True)
        df = df.sort_values("ts").reset_index(drop=True)
    return df


def fetch_ioda_events(entity_type: str,
                      entity_code: str,
                      start_ts: int,
                      end_ts: int,
                      format_: str = "codf") -> pd.DataFrame:
    """
    Fetch IODA outage events for the given entity and time window.
    Endpoint: /v2/outages/events
    Returns a DataFrame with columns including startTime, endTime, entityType, entityCode, datasources, etc.
    """
    url = f"{IODA_BASE}/outages/events"
    params = {
        "entityType": entity_type,
        "entityCode": entity_code,
        "from": start_ts,
        "until": end_ts,
        "format": format_,
    }
    data = http_get(url, params=params)

    # For format=codf, structure includes 'data' list with 'events'
    events = []
    if "data" in data:
        # CODF may wrap differently; try to normalize
        items = data.get("data", [])
        for item in items:
            # item may already be an event object; keep flexible
            events.append(item)
    elif isinstance(data, list):
        events = data
    else:
        # Try 'events' key
        events = data.get("events", [])

    if not events:
        return pd.DataFrame()

    # Normalize to DataFrame
    df = pd.json_normalize(events, max_level=2)
    # Common fields: startTime, endTime (epoch seconds), entity.type/code, dataSources, etc.
    # Harmonize names if present
    for col in ["startTime", "endTime"]:
        if col in df.columns:
            df[f"{col}_dt"] = pd.to_datetime(df[col], unit="s", utc=True)
    return df


def pivot_signals(signals_df: pd.DataFrame) -> pd.DataFrame:
    """
    Pivot a long 'signals_df' to wide format: one column per datasource.
    Returns DataFrame indexed by datetime with columns for each datasource.
    """
    if signals_df.empty:
        return pd.DataFrame()
    wide = signals_df.pivot_table(index="datetime", columns="datasource", values="value", aggfunc="mean")
    wide = wide.sort_index()
    wide = wide.rename_axis(None, axis=1).reset_index()
    return wide


def label_from_events(wide_df: pd.DataFrame, events_df: pd.DataFrame,
                      label_col: str = "outage_label") -> pd.DataFrame:
    """
    Given wide time-series (datetime-indexed or with 'datetime' column) and an events DataFrame
    (with startTime and endTime in epoch seconds), add a binary label indicating whether each
    timestamp falls inside any outage interval.
    """
    if wide_df.empty:
        return wide_df
    df = wide_df.copy()
    if "datetime" not in df.columns:
        df = df.reset_index().rename(columns={"index": "datetime"})
    df[label_col] = 0

    if events_df is None or events_df.empty:
        return df

    # Build interval list
    intervals: List[Tuple[pd.Timestamp, pd.Timestamp]] = []
    for _, row in events_df.iterrows():
        if "startTime" in row and "endTime" in row:
            start = pd.to_datetime(int(row["startTime"]), unit="s", utc=True)
            end = pd.to_datetime(int(row["endTime"]), unit="s", utc=True)
            intervals.append((start, end))

    if not intervals:
        return df

    # Efficient labeling: for each interval, set label=1
    # Assumes df['datetime'] is sorted
    df = df.sort_values("datetime").reset_index(drop=True)
    for (start, end) in intervals:
        mask = (df["datetime"] >= start) & (df["datetime"] <= end)
        df.loc[mask, label_col] = 1

    return df


def main():
    parser = argparse.ArgumentParser(description="Build a labeled multivariate time-series dataset from IODA signals and outages.")
    parser.add_argument("--entity-type", required=True, choices=["continent", "country", "region", "geoasn", "asn"], help="IODA entityType")
    parser.add_argument("--entity-code", required=True, help="IODA entityCode (e.g., US for country, 3303 for ASN)")

    parser.add_argument("--from", dest="from_", required=True, help="Start time (Unix seconds or ISO-8601)")
    parser.add_argument("--until", dest="until", required=True, help="End time (Unix seconds or ISO-8601)")

    parser.add_argument("--datasource", action="append", default=[], help="IODA datasource name; repeat for multiple (e.g., --datasource bgp --datasource ping-slash24)")
    parser.add_argument("--max-points", type=int, default=None, help="Max points per time-series (optional)")

    parser.add_argument("--out", default="ioda_dataset.csv", help="Output CSV path")
    parser.add_argument("--events-format", default="codf", choices=["codf", "ioda"], help="Event format")

    args = parser.parse_args()

    start_ts = to_unix_ts(args.from_)
    end_ts = to_unix_ts(args.until)

    if end_ts <= start_ts:
        print("Error: --until must be greater than --from", file=sys.stderr)
        sys.exit(1)

    # 1) Fetch signals for requested datasources
    all_signals = []
    ds_list = args.datasource or [None]  # if none provided, IODA returns all datasources
    print(f"[INFO] Fetching signals for entity {args.entity_type}/{args.entity_code} from {start_ts} to {end_ts}")
    for ds in ds_list:
        print(f"  - datasource={ds if ds else '(all)'}")
        df_sig = fetch_ioda_signals_raw(
            entity_type=args.entity_type,
            entity_code=args.entity_code,
            start_ts=start_ts,
            end_ts=end_ts,
            datasource=ds,
            max_points=args.max_points
        )
        if not df_sig.empty:
            all_signals.append(df_sig)

    if not all_signals:
        print("[WARN] No signals returned. Check entity/datasource/time range.")
        sys.exit(0)

    signals_df = pd.concat(all_signals, ignore_index=True)
    wide_df = pivot_signals(signals_df)

    # 2) Fetch outage events and label
    print("[INFO] Fetching outage events...")
    events_df = fetch_ioda_events(
        entity_type=args.entity_type,
        entity_code=args.entity_code,
        start_ts=start_ts,
        end_ts=end_ts,
        format_=args.events_format
    )
    if events_df.empty:
        print("[WARN] No outage events found in the time window. Proceeding with unlabeled (all zeros).")

    labeled_df = label_from_events(wide_df, events_df, label_col="outage_label")

    # 3) Save
    labeled_df.to_csv(args.out, index=False)
    print(f"[OK] Saved labeled dataset to: {args.out}")
    print(f"[OK] Columns: {list(labeled_df.columns)}")
    print(f"[OK] Row count: {len(labeled_df)}")


if __name__ == "__main__":
    main()
