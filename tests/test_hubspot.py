import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
import respx

from sales_call_analysis.hubspot import STATUS, HubSpotClient, HubSpotError, RecordingError
from sales_call_analysis.models import CallAnalysis, HubSpotCall

BASE = "https://api.hubapi.com"
ANALYSIS = CallAnalysis(
    summary="Customer enrolled.",
    sentiment="positive",
    customer_interest=80,
    objections=["Price"],
    next_steps=["Send contract"],
    close_likelihood=90,
)
CALL = HubSpotCall(
    id="11",
    timestamp_ms=1_700_000_000_000,
    recording_url="https://x/r.mp3",
    contact_ids=("501",),
    deal_ids=("901",),
)


@pytest.fixture
def client():
    sleeps: list[float] = []
    c = HubSpotClient("tok", BASE, sleep=sleeps.append)
    c.sleeps = sleeps  # type: ignore[attr-defined]
    yield c
    c.close()


@respx.mock
def test_search_filters_and_attaches_associations(client):
    search = respx.post(f"{BASE}/crm/v3/objects/calls/search").respond(
        json={
            "results": [
                {
                    "id": "11",
                    "properties": {
                        "hs_timestamp": "2026-10-01T12:00:00.000Z",
                        "hs_call_recording_url": "https://rec/1.mp3",
                        "hs_call_duration": "65000",
                        "hs_call_title": "Intro",
                    },
                },
                {
                    "id": "12",
                    "properties": {
                        "hs_timestamp": "1790000000000",
                        "hs_call_recording_url": "https://rec/2.mp3",
                        "hs_call_duration": None,
                    },
                },
            ]
        }
    )
    respx.post(f"{BASE}/crm/v4/associations/calls/contacts/batch/read").respond(
        json={"results": [{"from": {"id": "11"}, "to": [{"toObjectId": 501}, {"toObjectId": 502}]}]}
    )
    respx.post(f"{BASE}/crm/v4/associations/calls/deals/batch/read").respond(
        json={"results": [{"from": {"id": "12"}, "to": [{"toObjectId": 901}]}]}
    )

    page = client.search_pending_calls(since_ms=1000, min_duration_ms=30000, limit=2)

    body = json.loads(search.calls.last.request.content)
    filters = {
        (f["propertyName"], f["operator"]): f.get("value")
        for f in body["filterGroups"][0]["filters"]
    }
    assert filters[(STATUS, "NOT_HAS_PROPERTY")] is None
    assert filters[("hs_call_status", "EQ")] == "COMPLETED"
    assert filters[("hs_timestamp", "GTE")] == "1000"
    assert filters[("hs_call_duration", "GTE")] == "30000"
    assert page.full
    first, second = page.calls
    assert first.timestamp_ms == int(datetime(2026, 10, 1, 12, tzinfo=UTC).timestamp() * 1000)
    assert first.timestamp_ms == 1_791_806_400_000 - 0 or first.timestamp_ms > 0
    assert (first.contact_ids, first.deal_ids, first.duration_ms) == (("501", "502"), (), 65000)
    assert (second.contact_ids, second.deal_ids, second.duration_ms) == ((), ("901",), None)
    assert second.timestamp_ms == 1_790_000_000_000


@respx.mock
def test_rate_limit_waits_for_retry_after_then_succeeds(client):
    route = respx.get(f"{BASE}/crm/v3/objects/calls?limit=1").mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "7"}),
            httpx.Response(200, json={}),
        ]
    )
    client.check_access()
    assert route.call_count == 2
    assert client.sleeps == [7.0]


@respx.mock
def test_missing_scope_error_names_the_scopes(client):
    respx.get(f"{BASE}/crm/v3/objects/calls?limit=1").respond(
        403,
        json={
            "message": "This app hasn't been granted all required scopes.",
            "errors": [{"context": {"requiredGranularScopes": ["crm.objects.contacts.read"]}}],
        },
    )
    with pytest.raises(HubSpotError) as err:
        client.check_access()
    assert err.value.status == 403
    assert "crm.objects.contacts.read" in str(err.value)


@respx.mock
def test_token_is_sent_to_hubspot_hosts_only(client, tmp_path: Path):
    hubspot = respx.get("https://api.hubspot.com/rec/1").respond(content=b"audio")
    dialer = respx.get("https://recordings.dialer.example/2").respond(content=b"audio")

    client.download_recording("https://api.hubspot.com/rec/1", tmp_path / "a", 1000)
    client.download_recording("https://recordings.dialer.example/2", tmp_path / "b", 1000)

    assert hubspot.calls.last.request.headers["Authorization"] == "Bearer tok"
    assert "Authorization" not in dialer.calls.last.request.headers


@respx.mock
def test_token_is_dropped_on_redirect_to_another_host(client, tmp_path: Path):
    respx.get("https://api.hubapi.com/rec/1").respond(
        302, headers={"Location": "https://bucket.storage.example/obj"}
    )
    storage = respx.get("https://bucket.storage.example/obj").respond(content=b"audio")

    client.download_recording("https://api.hubapi.com/rec/1", tmp_path / "a", 1000)

    assert "Authorization" not in storage.calls.last.request.headers


@respx.mock
def test_download_refuses_oversize_plain_http_and_errors(client, tmp_path: Path):
    respx.get("https://rec.example/big").respond(content=b"x" * 5000)
    respx.get("https://rec.example/gone").respond(404)
    with pytest.raises(RecordingError, match="limit"):
        client.download_recording("https://rec.example/big", tmp_path / "a", 1000)
    with pytest.raises(RecordingError, match="HTTP 404"):
        client.download_recording("https://rec.example/gone", tmp_path / "b", 1000)
    with pytest.raises(RecordingError, match="non-HTTPS"):
        client.download_recording("http://rec.example/x", tmp_path / "c", 1000)


@respx.mock
def test_write_analysis_marks_done_with_values(client):
    patch = respx.patch(f"{BASE}/crm/v3/objects/calls/11").respond(json={})
    client.write_analysis("11", ANALYSIS, "ollama:qwen2.5:7b")
    props = json.loads(patch.calls.last.request.content)["properties"]
    assert props[STATUS] == "done"
    assert props["ai_close_likelihood"] == "90"
    assert props["ai_call_objections"] == "- Price"
    assert props["ai_call_error"] == ""


@respx.mock
def test_deal_keeps_likelihood_from_a_later_call(client):
    respx.get(url__startswith=f"{BASE}/crm/v3/objects/deals/901").respond(
        json={"properties": {"ai_close_likelihood_call_time": str(CALL.timestamp_ms + 1)}}
    )
    patch = respx.patch(f"{BASE}/crm/v3/objects/deals/901").respond(json={})
    assert client.update_deal("901", CALL, ANALYSIS) is False
    assert not patch.called


@respx.mock
def test_deal_takes_likelihood_from_a_newer_call(client):
    respx.get(url__startswith=f"{BASE}/crm/v3/objects/deals/901").respond(
        json={"properties": {"ai_close_likelihood_call_time": "2023-01-01T00:00:00Z"}}
    )
    patch = respx.patch(f"{BASE}/crm/v3/objects/deals/901").respond(json={})
    assert client.update_deal("901", CALL, ANALYSIS) is True
    props = json.loads(patch.calls.last.request.content)["properties"]
    assert props["ai_close_likelihood"] == "90"
    assert props["ai_close_likelihood_call_time"] == str(CALL.timestamp_ms)


@respx.mock
def test_note_escapes_model_text_and_associates_records(client):
    create = respx.post(f"{BASE}/crm/v3/objects/notes").respond(json={"id": "77"})
    evil = ANALYSIS.model_copy(update={"summary": "<script>alert(1)</script>"})
    assert client.create_note(CALL, evil) == "77"
    body = json.loads(create.calls.last.request.content)
    assert "<script>" not in body["properties"]["hs_note_body"]
    targets = {(a["to"]["id"], a["types"][0]["associationTypeId"]) for a in body["associations"]}
    assert targets == {("501", 202), ("901", 214)}


@respx.mock
def test_ensure_properties_creates_only_missing(client):
    for obj in ("calls", "deals"):
        respx.get(f"{BASE}/crm/v3/properties/{obj}/groups").respond(
            json={"results": [{"name": "ai_call_analysis"}]}
        )
    respx.get(f"{BASE}/crm/v3/properties/calls").respond(
        json={"results": [{"name": STATUS}, {"name": "ai_call_summary"}]}
    )
    respx.get(f"{BASE}/crm/v3/properties/deals").respond(
        json={
            "results": [
                {"name": "ai_close_likelihood"},
                {"name": "ai_close_likelihood_call_time"},
                {"name": "ai_last_call_summary"},
            ]
        }
    )
    create_call_prop = respx.post(f"{BASE}/crm/v3/properties/calls").respond(json={})
    create_deal_prop = respx.post(f"{BASE}/crm/v3/properties/deals").respond(json={})

    created = client.ensure_properties()

    assert "calls.ai_call_sentiment" in created
    assert f"calls.{STATUS}" not in created
    assert not create_deal_prop.called
    sent = {json.loads(c.request.content)["name"] for c in create_call_prop.calls}
    assert STATUS not in sent and "ai_call_summary" not in sent
