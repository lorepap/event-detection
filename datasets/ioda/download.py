"""Command-line utilities for downloading datasets from the IODA API."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Iterable, Optional, Sequence

if __package__ in {None, ""}:  # pragma: no cover - CLI execution path
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[2]))

from datasets.ioda.api import IODAClient, _normalize_timestamp  # type: ignore # pylint: disable=wrong-import-position

LOGGER = logging.getLogger("ioda.download")

DEFAULT_OUTPUT_ROOT = Path("data/ioda/raw")


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download outage data and signals from the IODA API.")
    parser.add_argument("--log-level", default="INFO", help="Logging level (default: INFO).")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # datasources ----------------------------------------------------------------
    p_ds = subparsers.add_parser("datasources", help="Fetch datasource metadata.")
    p_ds.add_argument("--output", type=Path, default=None, help="Optional path to write the datasources JSON.")
    p_ds.set_defaults(handler=_handle_datasources)

    # raw signals ----------------------------------------------------------------
    p_raw = subparsers.add_parser("signals-raw", help="Download raw signals for an entity across datasources.")
    _attach_signal_arguments(p_raw)
    p_raw.add_argument(
        "--datasource",
        dest="datasources",
        action="append",
        required=False,
        help="Datasource to fetch (repeatable). If omitted, the API default roll-up is returned.",
    )
    p_raw.set_defaults(handler=_handle_signals_raw)

    # event signals --------------------------------------------------------------
    p_event = subparsers.add_parser("signals-events", help="Download event-aligned signals for an entity.")
    _attach_signal_arguments(p_event)
    p_event.add_argument(
        "--datasource",
        dest="datasources",
        action="append",
        required=False,
        help="Datasource to fetch (repeatable).",
    )
    p_event.add_argument(
        "--event-id",
        dest="event_ids",
        action="append",
        required=False,
        help="Limit to specific event identifiers (repeatable).",
    )
    p_event.set_defaults(handler=_handle_signals_events)

    # outages/events -------------------------------------------------------------
    p_events = subparsers.add_parser("events", help="Download outage events for a time range.")
    p_events.add_argument("start", help="Start time (epoch seconds or ISO-8601).")
    p_events.add_argument("end", help="End time (epoch seconds or ISO-8601).")
    p_events.add_argument("--entity-type", dest="entity_type", help="Optional entity type filter (country, asn, ...)")
    p_events.add_argument("--entity-code", dest="entity_code", help="Optional entity code filter (e.g. US, 3356).")
    p_events.add_argument("--datasource", dest="datasource", help="Restrict to events detected by this datasource.")
    p_events.add_argument("--related-to", dest="related_to", help="Filter events related to a particular entity.")
    p_events.add_argument("--min-duration", dest="min_duration", type=int, help="Minimum duration filter (seconds).")
    p_events.add_argument("--limit", dest="limit", type=int, default=2000, help="Page size limit (default: 2000).")
    p_events.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT / "outages",
        help="Directory to store the events JSON payload.",
    )
    p_events.set_defaults(handler=_handle_outage_events)

    # outages/summary ------------------------------------------------------------
    p_summary = subparsers.add_parser("summary", help="Download outage summaries for a time range.")
    p_summary.add_argument("start", help="Start time (epoch seconds or ISO-8601).")
    p_summary.add_argument("end", help="End time (epoch seconds or ISO-8601).")
    p_summary.add_argument("--entity-type", dest="entity_type", required=True, help="Entity type to summarise (country, region, asn, ...)")
    p_summary.add_argument("--entity-code", dest="entity_code", required=True, help="Entity code to summarise (e.g. US, 3356).")
    p_summary.add_argument("--limit", dest="limit", type=int, default=2000, help="Page size limit (default: 2000).")
    p_summary.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT / "outages",
        help="Directory to store the summary JSON payload.",
    )
    p_summary.set_defaults(handler=_handle_outage_summary)

    return parser


def _attach_signal_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("entity_type", help="Entity type (e.g., country, region, asn).")
    parser.add_argument("entity_code", help="Entity code (e.g., US, 3356).")
    parser.add_argument("start", help="Start time (epoch seconds or ISO-8601, 'YYYY-MM-DD' is accepted).")
    parser.add_argument("end", help="End time (epoch seconds or ISO-8601, 'YYYY-MM-DD' is accepted).")
    parser.add_argument(
        "--timebin",
        type=int,
        default=300,
        help="Aggregation timebin for signals (seconds, default: 300).",
    )
    parser.add_argument(
        "--metric",
        type=str,
        default=None,
        help="Optional metric parameter passed to the signals endpoint.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT / "signals",
        help="Directory to store downloaded signal payloads.",
    )


# ---------------------------------------------------------------------------
# Command handlers
# ---------------------------------------------------------------------------


def _handle_datasources(_: argparse.Namespace, client: IODAClient) -> int:
    payload = client.list_datasources()
    LOGGER.info("Retrieved %d datasources", len(payload))
    print(json.dumps(payload, indent=2))  # noqa: T201
    return 0


def _handle_signals_raw(args: argparse.Namespace, client: IODAClient) -> int:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    start = _normalize_timestamp(args.start)
    end = _normalize_timestamp(args.end)
    datasources = args.datasources
    if not datasources:
        datasources = [item["datasource"] for item in client.list_datasources()]

    for datasource in datasources:
        payload = client.get_signals_raw(
            entity_type=args.entity_type,
            entity_code=args.entity_code,
            start=start,
            end=end,
            datasource=datasource,
            timebin=args.timebin,
            metric=args.metric,
        )
        label = datasource
        out_path = args.output_dir / "raw" / args.entity_type / args.entity_code
        out_path.mkdir(parents=True, exist_ok=True)
        file_path = out_path / _signal_filename("raw", label, start, end)
        _write_json(file_path, payload)
        LOGGER.info("Wrote raw signal (%s) to %s", label, file_path)
    return 0


def _handle_signals_events(args: argparse.Namespace, client: IODAClient) -> int:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    start = _normalize_timestamp(args.start)
    end = _normalize_timestamp(args.end)
    datasources = args.datasources
    if not datasources:
        datasources = [item["datasource"] for item in client.list_datasources()]
    event_ids: Optional[Sequence[str]] = args.event_ids

    for datasource in datasources:
        payload = client.get_signals_events(
            entity_type=args.entity_type,
            entity_code=args.entity_code,
            start=start,
            end=end,
            datasource=datasource,
            event_ids=event_ids,
            timebin=args.timebin,
        )
        label = datasource
        out_path = args.output_dir / "events" / args.entity_type / args.entity_code
        out_path.mkdir(parents=True, exist_ok=True)
        file_path = out_path / _signal_filename("events", label, start, end)
        _write_json(file_path, payload)
        LOGGER.info("Wrote event signal (%s) to %s", label, file_path)
    return 0


def _handle_outage_events(args: argparse.Namespace, client: IODAClient) -> int:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    start = _normalize_timestamp(args.start)
    end = _normalize_timestamp(args.end)
    payload = client.get_outage_events(
        start=start,
        end=end,
        entity_type=args.entity_type,
        entity_code=args.entity_code,
        datasource=args.datasource,
        related_to=args.related_to,
        min_duration=args.min_duration,
        pagination_limit=args.limit,
    )
    file_path = args.output_dir / _events_filename(start, end, args.entity_type, args.entity_code)
    _write_json(
        file_path,
        {
            "from": start,
            "until": end,
            "entity_type": args.entity_type,
            "entity_code": args.entity_code,
            "datasource": args.datasource,
            "events": payload,
        },
    )
    LOGGER.info("Wrote %d outage events to %s", len(payload), file_path)
    return 0


def _handle_outage_summary(args: argparse.Namespace, client: IODAClient) -> int:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    start = _normalize_timestamp(args.start)
    end = _normalize_timestamp(args.end)
    records = client.get_outage_summary(
        entity_type=args.entity_type,
        entity_code=args.entity_code,
        start=start,
        end=end,
        limit=args.limit,
    )
    file_path = args.output_dir / _summary_filename(start, end, args.entity_type, args.entity_code)
    _write_json(
        file_path,
        {
            "from": start,
            "until": end,
            "entity_type": args.entity_type,
            "entity_code": args.entity_code,
            "summaries": records,
        },
    )
    LOGGER.info("Wrote %d outage summary rows to %s", len(records), file_path)
    return 0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def _signal_filename(category: str, label: str, start: int, end: int) -> str:
    return f"signals_{category}_{label}_{start}_{end}.json"


def _events_filename(start: int, end: int, entity_type: Optional[str], entity_code: Optional[str]) -> str:
    parts = ["events", str(start), str(end)]
    if entity_type:
        parts.append(entity_type)
    if entity_code:
        parts.append(entity_code)
    return f"{'_'.join(parts)}.json"


def _summary_filename(start: int, end: int, entity_type: str, entity_code: str) -> str:
    return f"summary_{entity_type}_{entity_code}_{start}_{end}.json"


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    configure_logging(args.log_level)
    client = IODAClient()
    return args.handler(args, client)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
