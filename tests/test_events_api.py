from uuid import UUID

import pytest
from fastapi import HTTPException, Response
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from starlette.requests import Request

from app.receiver import main as receiver
from app.db.models import Event


@pytest.mark.parametrize("request_id", ["a", "Z9._:-" + "a" * 58])
def test_health_preserves_valid_request_id(client, request_id):
    response = client.get("/health", headers={"X-Request-ID": request_id})

    assert response.status_code == 200
    assert response.headers.get_list("X-Request-ID") == [request_id]


@pytest.mark.parametrize("request_id", [None, "", "bad id", "a" * 65])
def test_health_generates_missing_or_invalid_request_id(client, request_id):
    headers = {} if request_id is None else {"X-Request-ID": request_id}
    response = client.get("/health", headers=headers)

    assert response.status_code == 200
    generated = response.headers["X-Request-ID"]
    assert generated != request_id
    assert UUID(generated).version == 4


def request(request_id=None):
    headers = [] if request_id is None else [(b"x-request-id", request_id.encode())]
    return Request(
        {
            "type": "http",
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/events",
            "raw_path": b"/v1/events",
            "query_string": b"",
            "headers": headers,
            "server": ("testserver", 80),
            "client": ("127.0.0.1", 1234),
        }
    )


def test_event_ingestion_lists_details_and_attempt_history(database):
    with database() as db:
        response = Response()
        event = receiver.create_event(
            receiver.EventCreate(event_type=" payment.succeeded ", payload={"id": "pay_1"}),
            request("request-123"),
            response,
            idempotency_key=None,
            db=db,
            _=None,
        )
        route = next(route for route in receiver.app.routes if route.path == "/v1/events" and "POST" in route.methods)
        assert route.status_code == 202
        assert event.event_type == "payment.succeeded"
        assert event.status == "pending"
        assert UUID(str(event.id))
        assert response.headers["x-request-id"] == "request-123"

        page = receiver.list_events(limit=10, offset=0, status="pending", event_type=None, db=db, _=None)
        assert page.total == 1
        assert page.items[0].id == event.id
        detail = receiver.get_event(event.id, db=db, _=None)
        assert detail.payload == {"id": "pay_1"}
        assert receiver.list_attempts(event.id, db=db, _=None) == []


def test_idempotency_key_returns_existing_event(database):
    body = receiver.EventCreate(event_type="order.created", payload={"id": "ord_1"})
    with database() as db:
        first_response = Response()
        first = receiver.create_event(body, request(), first_response, "order-1", db, None)
        repeated_response = Response()
        repeated = receiver.create_event(body, request(), repeated_response, "order-1", db, None)
        route = next(route for route in receiver.app.routes if route.path == "/v1/events" and "POST" in route.methods)
        assert route.status_code == 202
        assert repeated_response.status_code == 200
        assert repeated.id == first.id
        assert receiver.list_events(limit=50, offset=0, status=None, event_type=None, db=db, _=None).total == 1


def test_database_unique_key_rolls_back_duplicate_transaction(database):
    with database() as db:
        db.add_all(
            [
                Event(event_type="test", payload={}, idempotency_key="same-key"),
                Event(event_type="test", payload={}, idempotency_key="same-key"),
            ]
        )
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()
        assert db.scalar(select(func.count()).select_from(Event)) == 0


def test_pagination_limits(database):
    with database() as db, pytest.raises(HTTPException):
        receiver.list_events(limit=0, offset=0, status=None, event_type=None, db=db, _=None)


def test_event_rejects_extra_fields_and_returns_request_id(client):
    response = client.post(
        "/v1/events",
        headers={"X-Request-ID": "unexpected-field"},
        json={"event_type": "ok", "payload": {}, "other": 1},
    )

    assert response.status_code == 422
    assert response.headers["X-Request-ID"] == "unexpected-field"
    assert response.json()["detail"][0]["loc"] == ["body", "other"]


@pytest.mark.parametrize(("value", "status"), [("é", 202), ("éa", 413)])
def test_event_payload_limit_counts_compact_utf8_bytes(client, monkeypatch, value, status):
    # The compact payload {"x":"é"} occupies exactly ten UTF-8 bytes.
    monkeypatch.setattr(receiver, "MAX_EVENT_PAYLOAD_BYTES", 10)
    response = client.post(
        "/v1/events",
        headers={"X-Request-ID": "payload-limit"},
        json={"event_type": "ok", "payload": {"x": value}},
    )

    assert response.status_code == status
    assert response.headers.get_list("X-Request-ID") == ["payload-limit"]
    if status == 202:
        assert response.json()["request_id"] == "payload-limit"


def test_replay_creates_a_new_event(database):
    with database() as db:
        original = receiver.create_event(
            receiver.EventCreate(event_type="user.created", payload={"id": 4}),
            request(),
            Response(),
            idempotency_key=None,
            db=db,
            _=None,
        )
        replay = receiver.replay_event(original.id, request(), Response(), db, None)
        assert replay.id != original.id
        assert replay.event_type == original.event_type
        assert replay.replayed_from_event_id == original.id
        page = receiver.list_events(limit=50, offset=0, status=None, event_type=None, db=db, _=None)
        assert page.total == 2


def test_configured_api_key_is_required(client, monkeypatch):
    created = client.post("/v1/events", json={"event_type": "auth.test", "payload": {"ok": True}})
    assert created.status_code == 202
    event_id = created.json()["id"]

    monkeypatch.setenv("RELAYGRID_API_KEY", "test-key")
    monkeypatch.delenv("RELAYGRID_AUTH_DISABLED", raising=False)

    endpoints = [
        ("POST", "/v1/events", {"json": {"event_type": "auth.test", "payload": {}}}),
        ("GET", "/v1/events", {}),
        ("GET", f"/v1/events/{event_id}", {}),
        ("GET", f"/v1/events/{event_id}/attempts", {}),
        ("POST", f"/v1/events/{event_id}/replay", {}),
    ]
    for method, path, kwargs in endpoints:
        for label, key in [("missing", None), ("empty", ""), ("wrong", "wrong-key")]:
            headers = {"X-Request-ID": f"auth-{label}"}
            if key is not None:
                headers["X-API-Key"] = key
            response = client.request(method, path, headers=headers, **kwargs)
            assert response.status_code == 401, (method, path, label)
            assert response.headers["X-Request-ID"] == f"auth-{label}"
            assert "test-key" not in response.text

    # Starlette decodes headers as latin-1; passing raw non-ASCII bytes must return 401, not 500.
    non_ascii = client.get(
        "/v1/events",
        headers=[(b"x-api-key", "é".encode("utf-8")), (b"x-request-id", b"auth-non-ascii")],
    )
    assert non_ascii.status_code == 401
    assert non_ascii.headers["X-Request-ID"] == "auth-non-ascii"

    authorized = client.get("/v1/events", headers={"X-API-Key": "test-key"})
    assert authorized.status_code == 200
    assert client.get("/health").status_code == 200
    assert client.get("/ready").status_code == 200


def test_auth_fails_closed_when_unconfigured_or_blank(client, monkeypatch):
    monkeypatch.delenv("RELAYGRID_AUTH_DISABLED", raising=False)

    monkeypatch.delenv("RELAYGRID_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="RELAYGRID_API_KEY"):
        receiver.validate_auth_config()
    response = client.get("/v1/events", headers={"X-Request-ID": "unconfigured-auth"})
    assert response.status_code == 401
    assert response.headers["X-Request-ID"] == "unconfigured-auth"

    monkeypatch.setenv("RELAYGRID_API_KEY", "")
    with pytest.raises(RuntimeError, match="empty or whitespace"):
        receiver.validate_auth_config()
    assert client.get("/v1/events").status_code == 401

    monkeypatch.setenv("RELAYGRID_API_KEY", "   ")
    monkeypatch.setenv("RELAYGRID_AUTH_DISABLED", "true")
    with pytest.raises(RuntimeError, match="empty or whitespace"):
        receiver.validate_auth_config()
    assert client.get("/v1/events").status_code == 401

    monkeypatch.setenv("RELAYGRID_API_KEY", "")
    monkeypatch.setenv("RELAYGRID_AUTH_DISABLED", "true")
    receiver.validate_auth_config()
    assert client.get("/v1/events").status_code == 200

    monkeypatch.delenv("RELAYGRID_API_KEY", raising=False)
    receiver.validate_auth_config()
    assert client.get("/v1/events").status_code == 200


def test_test_webhook_route_is_gated_by_env_flag(client, monkeypatch):
    monkeypatch.delenv("ENABLE_TEST_WEBHOOK", raising=False)
    assert client.post("/webhooks/test", json={"hello": "world"}).status_code == 404

    monkeypatch.setenv("ENABLE_TEST_WEBHOOK", "false")
    assert client.post("/webhooks/test", json={"hello": "world"}).status_code == 404

    monkeypatch.setenv("ENABLE_TEST_WEBHOOK", "true")
    enabled = client.post("/webhooks/test", json={"hello": "world"})
    assert enabled.status_code == 200
    assert enabled.json()["received"] is True
def test_replay_failed_events_dry_run_and_idempotency(database):
    with database() as db:
        failed_a = Event(event_type="order.failed", payload={"n": 1}, status="failed")
        failed_b = Event(event_type="order.failed", payload={"n": 2}, status="failed")
        pending = Event(event_type="order.failed", payload={"n": 3}, status="pending")
        db.add_all([failed_a, failed_b, pending])
        db.commit()
        db.refresh(failed_a)
        db.refresh(failed_b)

        dry_res = Response()
        dry_run = receiver.replay_failed_events(
            receiver.BatchReplayRequest(limit=10, event_type="order.failed", dry_run=True),
            request("dry-run-req"),
            dry_res,
            idempotency_key=None,
            db=db,
            _=None,
        )
        assert dry_res.status_code == 200
        assert dry_run.dry_run is True
        assert dry_run.matched == 2
        assert dry_run.replayed == 0
        assert set(dry_run.matched_event_ids) == {failed_a.id, failed_b.id}

        first = receiver.replay_failed_events(
            receiver.BatchReplayRequest(limit=10, event_type="order.failed", dry_run=False),
            request("batch-1"),
            Response(),
            idempotency_key="batch-key-1",
            db=db,
            _=None,
        )
        assert first.matched == 2
        assert first.replayed == 2
        assert first.skipped == 0

        replayed_rows = db.scalars(
            select(Event).where(Event.id.in_(first.replay_event_ids))
        ).all()
        assert {row.replayed_from_event_id for row in replayed_rows} == {failed_a.id, failed_b.id}

        second = receiver.replay_failed_events(
            receiver.BatchReplayRequest(limit=10, event_type="order.failed", dry_run=False),
            request("batch-2"),
            Response(),
            idempotency_key="batch-key-1",
            db=db,
            _=None,
        )
        assert second.matched == 2
        assert second.replayed == 0
        assert second.skipped == 2


def test_replay_failed_events_rejects_out_of_bounds_limit(client):
    response = client.post(
        "/v1/events/replay-failed",
        headers={"X-Request-ID": "bad-limit"},
        json={"limit": 101},
    )
    assert response.status_code == 422
    assert response.headers["X-Request-ID"] == "bad-limit"
