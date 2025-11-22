"""Unit tests for the IODA API client."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

import json
from argparse import Namespace
from pathlib import Path

from datasets.ioda import download as dl
from datasets.ioda.api import IODAClient, _normalize_timestamp


class _FakeResponse:
    def __init__(self, url: str, params: dict | None, payload: dict, status_code: int = 200) -> None:
        self.url = url
        self.params = params
        self._payload = payload
        self.status_code = status_code

    def json(self) -> dict:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP error {self.status_code}")


class _FakeSession:
    def __init__(self, payload: dict | None = None) -> None:
        self.payload = payload or {}
        self.calls: list[tuple[str, dict | None, float]] = []

    def get(self, url: str, params: dict | None = None, timeout: float | None = None) -> _FakeResponse:
        self.calls.append((url, params, timeout or 0.0))
        return _FakeResponse(url, params, self.payload)


def test_normalize_timestamp_supports_str_and_datetime() -> None:
    iso_value = "2024-01-01T00:00:00+00:00"
    dt_value = datetime(2024, 1, 1, tzinfo=timezone.utc)
    assert _normalize_timestamp(iso_value) == _normalize_timestamp(dt_value)


def test_normalize_timestamp_accepts_date_only() -> None:
    assert _normalize_timestamp("2024-01-01") == 1704067200


def test_handle_signals_raw_defaults_to_all_datasources(tmp_path: Path) -> None:
    class _Client:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str]] = []

        def list_datasources(self) -> list[dict[str, str]]:
            return [{"datasource": "bgp"}, {"datasource": "ping-slash24"}]

        def get_signals_raw(self, entity_type: str, entity_code: str, start: int, end: int, *, datasource: str | None = None, timebin: int = 300, metric: str | None = None) -> dict:
            self.calls.append((entity_type, datasource or "aggregate"))
            return {"data": {"values": []}}

    client = _Client()
    args = Namespace(
        entity_type="country",
        entity_code="US",
        start="2024-01-01",
        end="2024-01-02",
        datasources=None,
        timebin=300,
        metric=None,
        output_dir=tmp_path,
    )
    dl._handle_signals_raw(args, client)  # type: ignore[attr-defined]
    wrote_files = sorted(p.name for p in (tmp_path / "raw" / "country" / "US").iterdir())
    assert wrote_files == ["signals_raw_bgp_1704067200_1704153600.json", "signals_raw_ping-slash24_1704067200_1704153600.json"]
    assert client.calls == [("country", "bgp"), ("country", "ping-slash24")]


def test_handle_outage_summary_writes_file(tmp_path: Path) -> None:
    class _Client:
        def get_outage_summary(self, **_: object) -> list[dict[str, int]]:
            return [{"score": 1}, {"score": 2}]

    client = _Client()
    args = Namespace(
        start="2024-01-01",
        end="2024-01-02",
        entity_type="asn",
        entity_code="3356",
        limit=2000,
        output_dir=tmp_path,
    )
    dl._handle_outage_summary(args, client)  # type: ignore[attr-defined]
    output_files = list(tmp_path.glob("summary_*"))
    assert len(output_files) == 1
    content = json.loads(output_files[0].read_text())
    assert content["entity_type"] == "asn"
    assert len(content["summaries"]) == 2


def test_get_signals_raw_uses_expected_path_and_params() -> None:
    session = _FakeSession({"data": {"values": []}})
    client = IODAClient(session=session)
    payload = client.get_signals_raw("country", "US", 1704067200, 1704153600, datasource="bgp", timebin=600)
    assert payload == {"data": {"values": []}}
    assert len(session.calls) == 1
    url, params, timeout = session.calls[0]
    assert url.endswith("signals/raw/country/US")
    assert params == {"from": 1704067200, "until": 1704153600, "timebin": 600, "datasource": "bgp"}
    assert timeout == client.timeout


def test_get_outage_events_passes_optional_filters() -> None:
    session = _FakeSession({"data": [1, 2, 3]})
    client = IODAClient(session=session)
    events = client.get_outage_events(
        start=1704067200,
        end=1704153600,
        entity_type="country",
        entity_code="US",
        datasource="bgp",
        related_to="asn-123",
        min_duration=600,
        pagination_limit=100,
    )
    assert events == [1, 2, 3]
    url, params, _ = session.calls[0]
    assert url.endswith("outages/events")
    assert params == {
        "from": 1704067200,
        "until": 1704153600,
        "limit": 100,
        "entityType": "country",
        "entityCode": "US",
        "datasource": "bgp",
        "relatedTo": "asn-123",
        "minDuration": 600,
    }


def test_get_signals_events_supports_event_ids() -> None:
    session = _FakeSession({"data": {"values": [42]}})
    client = IODAClient(session=session)
    payload = client.get_signals_events(
        "asn",
        "1234",
        1704067200,
        1704153600,
        datasource="gtr",
        event_ids=["evt-1", "evt-2"],
    )
    assert payload["data"]["values"] == [42]
    url, params, _ = session.calls[0]
    assert url.endswith("signals/events/asn/1234")
    assert params["eventIds"] == "evt-1,evt-2"
