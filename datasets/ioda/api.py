"""Thin client for the IODA v2 API."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Mapping, MutableMapping, Optional, Sequence

import requests

LOGGER = logging.getLogger(__name__)

IODA_BASE_URL = "https://api.ioda.inetintel.cc.gatech.edu/v2/"


class IODAClient:
    """Convenience wrapper around the IODA JSON API."""

    def __init__(
        self,
        base_url: str = IODA_BASE_URL,
        session: Optional[requests.Session] = None,
        timeout: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/") + "/"
        self.session = session or requests.Session()
        self.timeout = timeout

    # ------------------------------------------------------------------
    # High-level helpers
    # ------------------------------------------------------------------
    def list_datasources(self) -> list[dict[str, Any]]:
        """Return metadata describing all published data sources."""
        payload = self._get_json("datasources/")
        return payload.get("data", [])

    def get_datasource(self, datasource: str) -> dict[str, Any]:
        """Fetch metadata for a specific datasource."""
        return self._get_json(f"datasources/{datasource}")

    def get_outage_summary(
        self,
        entity_type: str,
        entity_code: str,
        start: Any,
        end: Any,
        *,
        limit: int = 2000,
        related_to: Optional[str] = None,
        ignore_methods: Optional[Sequence[str]] = None,
        order_by: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Fetch labelled outage events for the given entity window."""

        params: MutableMapping[str, Any] = {
            "entityType": entity_type,
            "entityCode": entity_code,
            "from": _normalize_timestamp(start),
            "until": _normalize_timestamp(end),
            "limit": limit,
        }
        if related_to:
            params["relatedTo"] = related_to
        if ignore_methods:
            params["ignoreMethods"] = ",".join(ignore_methods)
        if order_by:
            params["orderBy"] = order_by
        payload = self._get_json("outages/summary", params=params)
        return payload.get("data", [])

    def get_outage_events(
        self,
        *,
        start: Any,
        end: Any,
        entity_type: Optional[str] = None,
        entity_code: Optional[str] = None,
        datasource: Optional[str] = None,
        related_to: Optional[str] = None,
        min_duration: Optional[int] = None,
        pagination_limit: int = 2000,
    ) -> list[dict[str, Any]]:
        """Query the outages/events endpoint with flexible filters."""

        params: MutableMapping[str, Any] = {
            "from": _normalize_timestamp(start),
            "until": _normalize_timestamp(end),
            "limit": pagination_limit,
        }
        if entity_type:
            params["entityType"] = entity_type
        if entity_code:
            params["entityCode"] = entity_code
        if datasource:
            params["datasource"] = datasource
        if related_to:
            params["relatedTo"] = related_to
        if min_duration is not None:
            params["minDuration"] = min_duration
        payload = self._get_json("outages/events", params=params)
        return payload.get("data", [])

    def get_signals_raw(
        self,
        entity_type: str,
        entity_code: str,
        start: Any,
        end: Any,
        *,
        datasource: Optional[str] = None,
        timebin: int = 300,
        metric: Optional[str] = None,
    ) -> dict[str, Any]:
        """Retrieve raw signal time series for a datasource/entity."""

        path = f"signals/raw/{entity_type}/{entity_code}"
        params: MutableMapping[str, Any] = {
            "from": _normalize_timestamp(start),
            "until": _normalize_timestamp(end),
            "timebin": timebin,
        }
        if datasource:
            params["datasource"] = datasource
        if metric:
            params["metric"] = metric
        return self._get_json(path, params=params)

    def get_signals_events(
        self,
        entity_type: str,
        entity_code: str,
        start: Any,
        end: Any,
        *,
        datasource: Optional[str] = None,
        event_ids: Optional[Sequence[str]] = None,
        timebin: int = 300,
    ) -> dict[str, Any]:
        """Retrieve event-aligned signals for the specified entity."""

        path = f"signals/events/{entity_type}/{entity_code}"
        params: MutableMapping[str, Any] = {
            "from": _normalize_timestamp(start),
            "until": _normalize_timestamp(end),
            "timebin": timebin,
        }
        if datasource:
            params["datasource"] = datasource
        if event_ids:
            params["eventIds"] = ",".join(str(event_id) for event_id in event_ids)
        return self._get_json(path, params=params)

    def get_topology(self, entity_type: str) -> dict[str, Any]:
        """Return topojson metadata for geo visualisations."""
        return self._get_json(f"topo/{entity_type}")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _get_json(self, path: str, params: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
        url = self.base_url + path.lstrip("/")
        LOGGER.debug("GET %s", url)
        response = self.session.get(url, params=params, timeout=self.timeout)
        response.raise_for_status()
        return response.json()


def _normalize_timestamp(value: Any) -> int:
    """Convert supported timestamp representations into epoch seconds."""

    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, datetime):
        dt = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        return int(dt.astimezone(timezone.utc).timestamp())

    text = str(value).strip()
    if _looks_like_date_only(text):
        text = _coerce_date_only(text)
    if text.isdigit():
        return int(text)
    if text.upper() == "NOW":
        return int(datetime.now(tz=timezone.utc).timestamp())
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.astimezone(timezone.utc).timestamp())


def _looks_like_date_only(value: str) -> bool:
    return len(value) == 10 and value.count("-") == 2


def _coerce_date_only(value: str) -> str:
    return f"{value}T00:00:00+00:00"
