"""Materialise ASN-level signal datasets from IODA API responses."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

if __package__ in {None, ""}:  # pragma: no cover
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[2]))

from datasets.ioda.api import IODAClient, _normalize_timestamp  # type: ignore # pylint: disable=wrong-import-position

LOGGER = logging.getLogger("ioda.prepare")


@dataclass(frozen=True)
class TimeWindow:
    start: int  # epoch seconds
    end: int    # epoch seconds

    def slug(self) -> str:
        return f"{self._format(self.start)}__{self._format(self.end)}"

    @staticmethod
    def _format(ts: int) -> str:
        return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build per-ASN signal datasets from IODA.")
    parser.add_argument("start", help="Start time (epoch seconds or ISO 8601, also accepts YYYY-MM-DD).")
    parser.add_argument("end", help="End time (epoch seconds or ISO 8601, also accepts YYYY-MM-DD).")
    parser.add_argument(
        "--asn",
        dest="asns",
        action="append",
        default=None,
        help="ASN to process (repeatable). If omitted, ASNs are inferred from outage events.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/ioda/processed"),
        help="Directory where prepared datasets are stored.",
    )
    parser.add_argument(
        "--timebin",
        type=int,
        default=300,
        help="Timebin for signal aggregation in seconds (defaults to 300).",
    )
    parser.add_argument(
        "--country",
        type=str,
        default="US",
        help="Country code used to filter ASNs (default: US).",
    )
    parser.add_argument(
        "--event-limit",
        type=int,
        default=2000,
        help="Pagination limit when discovering ASNs via outages/events (default: 2000).",
    )
    parser.add_argument(
        "--min-event-duration",
        type=int,
        default=300,
        help="Fallback duration (seconds) used when an event record omits duration.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        help="Logging level.",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = parse_args(argv)
    configure_logging(args.log_level)

    client = IODAClient()
    window = TimeWindow(
        start=_normalize_timestamp(args.start),
        end=_normalize_timestamp(args.end),
    )

    asn_codes = determine_asns(client, window, args.asns, args.event_limit, args.country)
    if not asn_codes:
        LOGGER.warning("No ASNs found for window %s – nothing to do.", window.slug())
        return 0

    datasources = [entry["datasource"] for entry in client.list_datasources()]
    LOGGER.info("Datasources discovered: %s", ", ".join(datasources))

    for asn in asn_codes:
        LOGGER.info("Processing ASN %s", asn)
        process_asn(
            client=client,
            asn=asn,
            window=window,
            datasources=datasources,
            timebin=args.timebin,
            output_root=args.output_root,
            min_event_duration=args.min_event_duration,
            country=args.country,
        )
    return 0


def determine_asns(
    client: IODAClient,
    window: TimeWindow,
    explicit_asns: Optional[list[str]],
    limit: int,
    country: str,
) -> list[str]:
    if explicit_asns:
        return sorted({asn.strip() for asn in explicit_asns if asn.strip()})

    LOGGER.info("Discovering ASNs with outage activity (%s)", window.slug())
    events = client.get_outage_events(
        start=window.start,
        end=window.end,
        entity_type="asn",
        entity_code=None,
        related_to=f"country/{country.upper()}",
        pagination_limit=limit,
    )
    codes: set[str] = set()
    for event in events:
        location = event.get("location") or ""
        if location.startswith("asn/"):
            codes.add(location.split("/", 1)[1])
    LOGGER.info("Detected %d ASNs from events.", len(codes))
    return sorted(codes)


def process_asn(
    *,
    client: IODAClient,
    asn: str,
    window: TimeWindow,
    datasources: list[str],
    timebin: int,
    output_root: Path,
    min_event_duration: int,
    country: str,
) -> None:
    asn_dir = output_root / window.slug() / f"asn_{asn}"
    signals_dir = asn_dir
    signals_dir.mkdir(parents=True, exist_ok=True)

    raw_df = fetch_signals_dataframe(client, asn, window, datasources, timebin)
    if raw_df.empty:
        LOGGER.warning("No signal data returned for ASN %s in window %s", asn, window.slug())
    else:
        raw_path = signals_dir / "signals.parquet"
        raw_df.to_parquet(raw_path)
        LOGGER.info("Wrote raw signals to %s", raw_path)

    events = fetch_event_records(client, asn, window, country, min_event_duration)
    if events:
        events_path = signals_dir / "events.json"
        events_path.write_text(json.dumps(events, indent=2), encoding="utf-8")
        LOGGER.info("Wrote %d event metadata entries to %s", len(events), events_path)
    else:
        LOGGER.info("No events detected for ASN %s in window %s", asn, window.slug())

    macro_events = merge_events_to_macros(events, asn)
    if macro_events:
        macro_path = signals_dir / "macro_events.json"
        macro_path.write_text(json.dumps(macro_events, indent=2), encoding="utf-8")
        LOGGER.info("Wrote %d macro events to %s", len(macro_events), macro_path)

    if raw_df.empty:
        return

    sample_step = timebin if timebin > 0 else infer_step_seconds(raw_df.index)
    labelled_df = apply_alert_labels(raw_df, events, min_event_duration, sample_step)
    labelled_df = apply_macro_labels(labelled_df, macro_events, min_event_duration, sample_step)
    event_rows = labelled_df[labelled_df["event_ids"] != ""].copy()
    labelled_path = signals_dir / "signals_with_labels.parquet"
    labelled_df.to_parquet(labelled_path)
    LOGGER.info("Wrote labelled signal frame to %s", labelled_path)

    if not event_rows.empty:
        events_dataset_path = signals_dir / "signals_events.parquet"
        event_rows.to_parquet(events_dataset_path)
        LOGGER.info("Wrote event-only signal frame to %s", events_dataset_path)


def fetch_signals_dataframe(
    client: IODAClient,
    asn: str,
    window: TimeWindow,
    datasources: list[str],
    timebin: int,
) -> pd.DataFrame:
    frames: list[pd.Series] = []
    for datasource in datasources:
        try:
            payload = client.get_signals_raw(
                entity_type="asn",
                entity_code=asn,
                start=window.start,
                end=window.end,
                datasource=datasource,
                timebin=timebin,
            )
        except Exception as exc:  # pylint: disable=broad-except
            LOGGER.warning("Failed to fetch %s signal for ASN %s: %s", datasource, asn, exc)
            continue

        entries = flatten_signal_payload(payload)
        for entry in entries:
            values = entry.get("values") or []
            if not values:
                continue
            start_epoch = int(entry["from"])
            step = int(entry["step"])
            index = pd.to_datetime(
                np.arange(start_epoch, start_epoch + step * len(values), step, dtype=np.int64),
                unit="s",
                utc=True,
            )
            column_name = entry["datasource"]
            subtype = entry.get("subtype")
            if subtype:
                column_name = f"{column_name}.{subtype}"
            series = pd.Series(values, index=index, name=column_name, dtype="float64")
            frames.append(series)

    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, axis=1).sort_index()
    df = df[~df.index.duplicated(keep="first")]
    if timebin and timebin > 0:
        freq = f"{int(timebin)}S"
        df = df.resample(freq).mean()
    return df


def flatten_signal_payload(payload: dict) -> list[dict]:
    entries: list[dict] = []
    for chunk in payload.get("data", []):
        if isinstance(chunk, dict):
            entries.append(chunk)
        elif isinstance(chunk, list):
            for item in chunk:
                if isinstance(item, dict):
                    entries.append(item)
    return entries


def fetch_event_records(
    client: IODAClient,
    asn: str,
    window: TimeWindow,
    country: str,
    min_event_duration: int,
) -> list[dict]:
    try:
        raw_events = client.get_outage_events(
            start=window.start,
            end=window.end,
            entity_type="asn",
            entity_code=asn,
            related_to=f"country/{country.upper()}",
        )
    except Exception as exc:  # pylint: disable=broad-except
        LOGGER.warning("Failed to fetch events for ASN %s: %s", asn, exc)
        return []

    events: list[dict] = []
    for event in raw_events:
        start = int(event.get("start", window.start))
        duration = int(event.get("duration") or 0)
        if duration <= 0:
            duration = min_event_duration
        end = start + duration
        events.append(
            {
                "event_id": f"{event.get('datasource', 'unknown')}_{start}",
                "datasource": event.get("datasource"),
                "start": start,
                "duration": duration,
                "end": end,
                "score": event.get("score"),
                "location": event.get("location"),
                "location_name": event.get("location_name"),
                "method": event.get("method"),
                "status": event.get("status"),
                "fraction": event.get("fraction"),
                "uncertainty": event.get("uncertainty"),
            }
        )
    return events


def merge_events_to_macros(events: list[dict], asn: str) -> list[dict]:
    if not events:
        return []

    sorted_events = sorted(events, key=lambda item: item["start"])
    macros: list[dict] = []

    for alert in sorted_events:
        start = alert["start"]
        end = alert.get("end", start + alert.get("duration", 0))
        overlapping = [macro for macro in macros if macro["start"] < end and start < macro["end"]]

        if not overlapping:
            macros.append(
                {
                    "start": start,
                    "end": end,
                    "alerts": [alert],
                }
            )
            continue

        primary = overlapping[0]
        primary["alerts"].append(alert)
        primary["start"] = min(primary["start"], start)
        primary["end"] = max(primary["end"], end)

        for extra in overlapping[1:]:
            primary["alerts"].extend(extra["alerts"])
            primary["start"] = min(primary["start"], extra["start"])
            primary["end"] = max(primary["end"], extra["end"])
            macros.remove(extra)

    result: list[dict] = []
    for idx, macro in enumerate(macros, start=1):
        alerts = macro["alerts"]
        datasources = sorted({alert.get("datasource", "") or "unknown" for alert in alerts})
        alert_ids = [alert["event_id"] for alert in alerts]
        result.append(
            {
                "event_id": f"macro_{asn}_{idx:04d}",
                "start": macro["start"],
                "end": macro["end"],
                "duration": macro["end"] - macro["start"],
                "datasources": datasources,
                "alert_ids": alert_ids,
            }
        )
    return result


def apply_alert_labels(
    signals_df: pd.DataFrame,
    events: list[dict],
    min_event_duration: int,
    sample_step: int,
) -> pd.DataFrame:
    labelled = signals_df.copy()
    labelled["alert_ids"] = ""
    labelled["alert_sources"] = ""

    if not events:
        return labelled

    index_seconds = labelled.index.view("int64") // 10**9
    base_step = sample_step or infer_step_seconds(labelled.index) or min_event_duration

    for alert in events:
        start = alert["start"]
        end = alert.get("end", start + base_step)
        mask = (index_seconds >= start) & (index_seconds < end)
        if not mask.any():
            continue
        _append_labels(labelled, mask, alert["event_id"], alert.get("datasource", ""), "alert_ids", "alert_sources")

    return labelled


def apply_macro_labels(
    labelled_df: pd.DataFrame,
    macro_events: list[dict],
    min_event_duration: int,
    sample_step: int,
) -> pd.DataFrame:
    df = labelled_df.copy()
    df["event_ids"] = ""
    df["event_sources"] = ""

    if not macro_events:
        return df

    index_seconds = df.index.view("int64") // 10**9
    base_step = sample_step or infer_step_seconds(df.index) or min_event_duration

    for macro in macro_events:
        start = macro["start"]
        end = macro.get("end", start + base_step)
        mask = (index_seconds >= start) & (index_seconds < end)
        if not mask.any():
            continue
        sources = ";".join(sorted(macro.get("datasources", [])))
        _append_labels(df, mask, macro["event_id"], sources, "event_ids", "event_sources")

    return df


def infer_step_seconds(index: pd.Index) -> int:
    if len(index) < 2:
        return 0
    diffs = index.to_series().diff().dropna().dt.total_seconds()
    if diffs.empty:
        return 0
    return int(diffs.min())


def _append_labels(
    df: pd.DataFrame,
    mask: np.ndarray,
    id_value: str,
    source_value: str,
    id_column: str,
    source_column: str,
) -> None:
    current_ids = df.loc[mask, id_column]
    current_sources = df.loc[mask, source_column]

    new_ids = current_ids.copy()
    new_ids[current_ids == ""] = id_value
    new_ids[current_ids != ""] = current_ids[current_ids != ""] + ";" + id_value

    source_str = source_value or ""
    new_sources = current_sources.copy()
    if source_str:
        new_sources[current_sources == ""] = source_str
        new_sources[current_sources != ""] = current_sources[current_sources != ""] + ";" + source_str

    df.loc[mask, id_column] = new_ids
    df.loc[mask, source_column] = new_sources


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
