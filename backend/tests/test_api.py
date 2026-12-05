"""End-to-end tests for the embedding-only central API."""
from __future__ import annotations

from conftest import auth, enroll_body, identify_body, one_hot


def test_enroll_and_identify_known(harness):
    client, app, settings = harness

    enrolled = client.post("/v1/enroll", json=enroll_body(), headers=auth())
    assert enrolled.status_code == 200, enrolled.text
    assert enrolled.json()["student_id"] == "SUTRAM-001"
    assert enrolled.headers["X-Gallery-Version"] == "1"
    assert app.state.db.gallery_version("tenant-a") == 1

    result = client.post("/v1/identify", json=identify_body(), headers=auth())
    assert result.status_code == 200, result.text
    body = result.json()
    assert body["decision"] == "known"
    assert body["student_id"] == "SUTRAM-001"
    assert body["name"] == "Aarav Sharma"
    assert body["similarity"] == 1.0
    assert body["threshold"] == settings.cosine_threshold
    assert body["gallery_version"] == 1
    assert body["webhook_queued"] is True
    assert body["chance_level"] == "1/130"
    assert "aligned_crop" not in body and "embedding" not in body

    events = client.get("/v1/events", headers=auth()).json()["events"]
    assert len(events) == 1
    assert events[0]["identity_id"] == enrolled.json()["identity_id"]
    assert events[0]["camera_id"] == "cam-entrance-1"

    delivery = client.get(
        "/v1/webhook/status", params={"event_id": body["event_id"]}, headers=auth()
    ).json()
    assert delivery["status"] == "pending"
    assert "WEBHOOK_URL" in delivery["last_error"]


def test_unknown_probe_still_creates_event(harness):
    client, _, _ = harness
    assert client.post("/v1/enroll", json=enroll_body(), headers=auth()).status_code == 200

    result = client.post(
        "/v1/identify", json=identify_body(embedding=one_hot(1)), headers=auth()
    )
    body = result.json()
    assert result.status_code == 200
    assert body["decision"] == "unknown"
    assert body["identity_id"] is None and body["name"] is None
    assert body["similarity"] == 0.0

    events = client.get("/v1/events", headers=auth()).json()["events"]
    assert events[0]["decision"] == "unknown"
    assert events[0]["identity_id"] is None


def test_tenants_are_isolated(harness):
    client, _, _ = harness
    assert client.post("/v1/enroll", json=enroll_body(), headers=auth("tenant-a")).status_code == 200
    other = client.post("/v1/identify", json=identify_body(), headers=auth("tenant-b"))
    assert other.status_code == 200
    assert other.json()["decision"] == "unknown"
    # An identify attempt still stores an (unknown) event for that tenant, but no identity.
    events_b = client.get("/v1/events", headers=auth("tenant-b")).json()["events"]
    assert len(events_b) == 1 and events_b[0]["decision"] == "unknown"
    assert events_b[0]["identity_id"] is None


def test_duplicate_and_validation_errors(harness):
    client, _, _ = harness
    assert client.post("/v1/enroll", json=enroll_body(), headers=auth()).status_code == 200

    duplicate = client.post("/v1/enroll", json=enroll_body(), headers=auth())
    assert duplicate.status_code == 409
    other_student_same_image = client.post(
        "/v1/enroll", json=enroll_body(student_id="SUTRAM-002"), headers=auth()
    )
    assert other_student_same_image.status_code == 409

    assert client.post(
        "/v1/enroll", json=enroll_body(preprocess_signature="wrong"), headers=auth()
    ).status_code == 422
    assert client.post("/v1/enroll", json=enroll_body(dim=128), headers=auth()).status_code == 422
    assert client.post(
        "/v1/enroll", json=enroll_body(embedding=[1.0] * 512), headers=auth()
    ).status_code == 422


def test_auth_and_missing_tenant(harness):
    client, _, _ = harness
    assert client.post("/v1/identify", json=identify_body()).status_code == 401
    assert client.post(
        "/v1/identify", json=identify_body(), headers={"Authorization": "Bearer not-a-jwt"}
    ).status_code == 401
    assert client.post("/v1/identify", json=identify_body(), headers=auth("ghost")).status_code == 403
    assert client.get("/health").status_code == 200


def test_cors_allowlist_and_preflight(harness):
    client, _, _ = harness
    allowed = client.options(
        "/v1/identify",
        headers={
            "Origin": "http://127.0.0.1:8765",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization,content-type",
        },
    )
    assert allowed.status_code == 200
    assert allowed.headers["Access-Control-Allow-Origin"] == "http://127.0.0.1:8765"
    assert "Authorization" in allowed.headers["Access-Control-Allow-Headers"]

    blocked = client.options(
        "/v1/identify",
        headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"},
    )
    assert "Access-Control-Allow-Origin" not in blocked.headers
