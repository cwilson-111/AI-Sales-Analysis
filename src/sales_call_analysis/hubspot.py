"""The HubSpot API calls this service needs, with retries on rate limits."""

from __future__ import annotations

import html
import ipaddress
import logging
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from .models import CallAnalysis, HubSpotCall

log = logging.getLogger(__name__)

GROUP = "ai_call_analysis"
GROUP_LABEL = "AI call analysis"
STATUS = "ai_call_analysis_status"

# HubSpot-defined association type IDs.
NOTE_TO_CONTACT = 202
NOTE_TO_DEAL = 214

# Properties this service owns, per object type.
CALL_PROPERTIES: list[dict[str, Any]] = [
    {
        "name": STATUS,
        "label": "AI analysis status",
        "type": "enumeration",
        "fieldType": "select",
        "options": [
            {"label": "Done", "value": "done", "displayOrder": 0},
            {"label": "Skipped", "value": "skipped", "displayOrder": 1},
            {"label": "Failed", "value": "failed", "displayOrder": 2},
        ],
    },
    {"name": "ai_call_summary", "label": "AI summary", "type": "string", "fieldType": "textarea"},
    {
        "name": "ai_call_sentiment",
        "label": "AI customer sentiment",
        "type": "enumeration",
        "fieldType": "select",
        "options": [
            {"label": "Positive", "value": "positive", "displayOrder": 0},
            {"label": "Neutral", "value": "neutral", "displayOrder": 1},
            {"label": "Negative", "value": "negative", "displayOrder": 2},
        ],
    },
    {
        "name": "ai_customer_interest",
        "label": "AI customer interest (0-100)",
        "type": "number",
        "fieldType": "number",
    },
    {
        "name": "ai_close_likelihood",
        "label": "AI close likelihood (0-100)",
        "type": "number",
        "fieldType": "number",
    },
    {
        "name": "ai_call_objections",
        "label": "AI objections",
        "type": "string",
        "fieldType": "textarea",
    },
    {
        "name": "ai_call_next_steps",
        "label": "AI next steps",
        "type": "string",
        "fieldType": "textarea",
    },
    {
        "name": "ai_call_analyzed_at",
        "label": "AI analyzed at",
        "type": "datetime",
        "fieldType": "date",
    },
    {"name": "ai_call_model", "label": "AI model", "type": "string", "fieldType": "text"},
    {
        "name": "ai_call_error",
        "label": "AI analysis error",
        "type": "string",
        "fieldType": "textarea",
    },
]

DEAL_PROPERTIES: list[dict[str, Any]] = [
    {
        "name": "ai_close_likelihood",
        "label": "AI close likelihood (0-100)",
        "type": "number",
        "fieldType": "number",
    },
    {
        "name": "ai_close_likelihood_call_time",
        "label": "AI close likelihood: call time",
        "type": "datetime",
        "fieldType": "date",
    },
    {
        "name": "ai_last_call_summary",
        "label": "AI last call summary",
        "type": "string",
        "fieldType": "textarea",
    },
]

_CALL_FIELDS = ["hs_timestamp", "hs_call_recording_url", "hs_call_duration", "hs_call_title"]
# HubSpot's limit for a textarea value is 65,536 characters.
_TEXT_LIMIT = 60_000
_RETRY_STATUSES = {429, 500, 502, 503, 504}
_HUBSPOT_HOST_SUFFIXES = (".hubapi.com", ".hubspot.com", ".hubspotusercontent.com")


class HubSpotError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"HubSpot {status}: {message}")
        self.status = status


class RecordingError(Exception):
    pass


@dataclass(frozen=True)
class SearchPage:
    calls: list[HubSpotCall]
    # True when HubSpot returned a full page, so more may follow.
    full: bool


def _error_message(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text[:500]
    message = str(body.get("message") or body)
    # A 403 for a missing scope lists the scopes the token needs.
    for error in body.get("errors") or []:
        scopes = (error.get("context") or {}).get("requiredGranularScopes")
        if scopes:
            message += f" (token needs scopes: {', '.join(scopes)})"
    return message


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _bullets(items: Iterable[str]) -> str:
    return "\n".join(f"- {item}" for item in items) or "None"


def _trim(text: str) -> str:
    return text if len(text) <= _TEXT_LIMIT else text[: _TEXT_LIMIT - 1] + "…"


class HubSpotClient:
    def __init__(
        self,
        token: str,
        base_url: str = "https://api.hubapi.com",
        *,
        http: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        max_retries: int = 5,
    ) -> None:
        self._token = token
        self._base_url = base_url.rstrip("/")
        self._api_host = urlsplit(self._base_url).hostname or ""
        self._http = http or httpx.Client(timeout=httpx.Timeout(60, connect=15))
        self._sleep = sleep
        self._max_retries = max_retries

    def close(self) -> None:
        self._http.close()

    # -- transport -------------------------------------------------------

    def _request(self, method: str, path: str, json: Any = None) -> Any:
        url = f"{self._base_url}{path}"
        headers = {"Authorization": f"Bearer {self._token}"}
        for attempt in range(self._max_retries + 1):
            try:
                response = self._http.request(method, url, json=json, headers=headers)
            except httpx.TransportError as exc:
                if attempt == self._max_retries:
                    raise HubSpotError(0, f"{method} {path}: {exc}") from exc
                self._sleep(min(2**attempt, 30))
                continue
            if response.status_code in _RETRY_STATUSES and attempt < self._max_retries:
                retry_after = response.headers.get("Retry-After")
                delay = float(retry_after) if retry_after else min(2**attempt, 30)
                log.info(
                    "HubSpot %s on %s %s, retrying in %.0f s",
                    response.status_code,
                    method,
                    path,
                    delay,
                )
                self._sleep(delay)
                continue
            if response.status_code >= 400:
                raise HubSpotError(
                    response.status_code, f"{method} {path}: {_error_message(response)}"
                )
            return response.json() if response.content else None
        raise AssertionError("unreachable")

    # -- schema ------------------------------------------------------------

    def ensure_properties(self) -> list[str]:
        """Create the property group and any missing properties on calls and
        deals. Returns the names created, as "object.property"."""
        created: list[str] = []
        for object_type, wanted in (("calls", CALL_PROPERTIES), ("deals", DEAL_PROPERTIES)):
            groups = self._request("GET", f"/crm/v3/properties/{object_type}/groups")
            if not any(group["name"] == GROUP for group in groups["results"]):
                self._request(
                    "POST",
                    f"/crm/v3/properties/{object_type}/groups",
                    {"name": GROUP, "label": GROUP_LABEL},
                )
            existing = self._request("GET", f"/crm/v3/properties/{object_type}")
            names = {prop["name"] for prop in existing["results"]}
            for prop in wanted:
                if prop["name"] not in names:
                    self._request(
                        "POST", f"/crm/v3/properties/{object_type}", {**prop, "groupName": GROUP}
                    )
                    created.append(f"{object_type}.{prop['name']}")
        return created

    # -- reading calls -------------------------------------------------------

    def search_pending_calls(
        self, since_ms: int, min_duration_ms: int, limit: int = 100
    ) -> SearchPage:
        """Completed, recorded calls at or after `since_ms` that this service
        hasn't finished with, oldest first, with their contacts and deals."""
        filters = [
            {"propertyName": "hs_call_recording_url", "operator": "HAS_PROPERTY"},
            {"propertyName": "hs_call_status", "operator": "EQ", "value": "COMPLETED"},
            {"propertyName": STATUS, "operator": "NOT_HAS_PROPERTY"},
            {"propertyName": "hs_timestamp", "operator": "GTE", "value": str(since_ms)},
        ]
        if min_duration_ms > 0:
            filters.append(
                {
                    "propertyName": "hs_call_duration",
                    "operator": "GTE",
                    "value": str(min_duration_ms),
                }
            )
        body = {
            "filterGroups": [{"filters": filters}],
            "sorts": [{"propertyName": "hs_timestamp", "direction": "ASCENDING"}],
            "properties": _CALL_FIELDS,
            "limit": limit,
        }
        results = self._request("POST", "/crm/v3/objects/calls/search", body)["results"]
        ids = [result["id"] for result in results]
        contacts = self._associated(ids, "contacts")
        deals = self._associated(ids, "deals")
        calls = []
        for result in results:
            props = result["properties"]
            duration = props.get("hs_call_duration")
            calls.append(
                HubSpotCall(
                    id=result["id"],
                    timestamp_ms=_timestamp_ms(props["hs_timestamp"]),
                    recording_url=props["hs_call_recording_url"],
                    duration_ms=int(float(duration)) if duration else None,
                    title=props.get("hs_call_title"),
                    contact_ids=tuple(contacts.get(result["id"], ())),
                    deal_ids=tuple(deals.get(result["id"], ())),
                )
            )
        return SearchPage(calls=calls, full=len(results) >= limit)

    def _associated(self, call_ids: list[str], to_type: str) -> dict[str, list[str]]:
        if not call_ids:
            return {}
        response = self._request(
            "POST",
            f"/crm/v4/associations/calls/{to_type}/batch/read",
            {"inputs": [{"id": call_id} for call_id in call_ids]},
        )
        return {
            str(item["from"]["id"]): [str(to["toObjectId"]) for to in item.get("to", [])]
            for item in response.get("results", [])
        }

    # -- recordings ----------------------------------------------------------

    def _may_send_token(self, host: str) -> bool:
        return host == self._api_host or host.endswith(_HUBSPOT_HOST_SUFFIXES)

    def download_recording(self, url: str, dest: Path, max_bytes: int) -> int:
        """Stream the recording to `dest`. The HubSpot token goes only to
        HubSpot's own hosts (httpx drops it on a redirect to another host);
        other dialers' URLs are fetched without it. Returns the byte count."""
        parts = urlsplit(url)
        host = parts.hostname or ""
        if parts.scheme != "https" and not (parts.scheme == "http" and _is_loopback(host)):
            raise RecordingError(f"refusing a non-HTTPS recording URL on {host or url!r}")
        headers = {"Authorization": f"Bearer {self._token}"} if self._may_send_token(host) else {}
        written = 0
        try:
            with self._http.stream(
                "GET", url, headers=headers, follow_redirects=True, timeout=300
            ) as response:
                if response.status_code >= 400:
                    raise RecordingError(
                        f"recording download from {host} failed with HTTP {response.status_code}"
                    )
                with dest.open("wb") as out:
                    for chunk in response.iter_bytes(1 << 16):
                        written += len(chunk)
                        if written > max_bytes:
                            raise RecordingError(
                                f"recording is over the {max_bytes // (1 << 20)} MB limit"
                            )
                        out.write(chunk)
        except httpx.HTTPError as exc:
            raise RecordingError(f"recording download from {host} failed: {exc}") from exc
        if written == 0:
            raise RecordingError(f"recording from {host} is empty")
        return written

    # -- writing results -------------------------------------------------------

    def write_analysis(self, call_id: str, analysis: CallAnalysis, model: str) -> None:
        """Store the analysis on the call and mark it done (last, so a crash
        before this leaves the call to be picked up again)."""
        self._request(
            "PATCH",
            f"/crm/v3/objects/calls/{call_id}",
            {
                "properties": {
                    "ai_call_summary": _trim(analysis.summary),
                    "ai_call_sentiment": analysis.sentiment,
                    "ai_customer_interest": str(analysis.customer_interest),
                    "ai_close_likelihood": str(analysis.close_likelihood),
                    "ai_call_objections": _trim(_bullets(analysis.objections)),
                    "ai_call_next_steps": _trim(_bullets(analysis.next_steps)),
                    "ai_call_analyzed_at": str(int(time.time() * 1000)),
                    "ai_call_model": model,
                    "ai_call_error": "",
                    STATUS: "done",
                }
            },
        )

    def mark_call(self, call_id: str, status: str, error: str) -> None:
        """Mark a call skipped or failed, so the search stops returning it."""
        self._request(
            "PATCH",
            f"/crm/v3/objects/calls/{call_id}",
            {"properties": {STATUS: status, "ai_call_error": _trim(error)}},
        )

    def clear_call(self, call_id: str) -> None:
        """Forget this service's status on a call, so it is analyzed again."""
        self._request(
            "PATCH",
            f"/crm/v3/objects/calls/{call_id}",
            {"properties": {STATUS: "", "ai_call_error": ""}},
        )

    def create_note(self, call: HubSpotCall, analysis: CallAnalysis) -> str:
        """A timeline note on the call's contacts and deals. Returns its ID."""
        title = html.escape(call.title or "Call")

        def items(values: list[str]) -> str:
            return "".join(f"<li>{html.escape(v)}</li>" for v in values) or "<li>None</li>"

        body = (
            f"<p><strong>AI call analysis: {title}</strong></p>"
            f"<p>{html.escape(analysis.summary)}</p>"
            f"<p>Sentiment: {analysis.sentiment}. Interest: {analysis.customer_interest}/100. "
            f"Close likelihood: {analysis.close_likelihood}/100.</p>"
            f"<p><strong>Objections</strong></p><ul>{items(analysis.objections)}</ul>"
            f"<p><strong>Next steps</strong></p><ul>{items(analysis.next_steps)}</ul>"
        )
        associations = [
            {"to": {"id": cid}, "types": [_defined(NOTE_TO_CONTACT)]} for cid in call.contact_ids
        ] + [{"to": {"id": did}, "types": [_defined(NOTE_TO_DEAL)]} for did in call.deal_ids]
        note = self._request(
            "POST",
            "/crm/v3/objects/notes",
            {
                "properties": {"hs_timestamp": str(call.timestamp_ms), "hs_note_body": _trim(body)},
                "associations": associations,
            },
        )
        return str(note["id"])

    def update_deal(self, deal_id: str, call: HubSpotCall, analysis: CallAnalysis) -> bool:
        """Set the deal's close likelihood from this call, unless a later call
        has already set it. Returns whether the deal changed."""
        deal = self._request(
            "GET", f"/crm/v3/objects/deals/{deal_id}?properties=ai_close_likelihood_call_time"
        )
        current = (deal.get("properties") or {}).get("ai_close_likelihood_call_time")
        if current and _timestamp_ms(current) > call.timestamp_ms:
            return False
        self._request(
            "PATCH",
            f"/crm/v3/objects/deals/{deal_id}",
            {
                "properties": {
                    "ai_close_likelihood": str(analysis.close_likelihood),
                    "ai_close_likelihood_call_time": str(call.timestamp_ms),
                    "ai_last_call_summary": _trim(analysis.summary),
                }
            },
        )
        return True

    def check_access(self) -> None:
        """Fail early on a bad token or missing call scopes."""
        self._request("GET", "/crm/v3/objects/calls?limit=1")


def _defined(type_id: int) -> dict[str, Any]:
    return {"associationCategory": "HUBSPOT_DEFINED", "associationTypeId": type_id}


def _timestamp_ms(value: str) -> int:
    """HubSpot datetimes come back as ISO 8601 ("2026-10-12T14:36:31.123Z")
    or, when set as such, epoch milliseconds."""
    if value.isdigit():
        return int(value)
    from datetime import datetime

    return int(datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp() * 1000)
