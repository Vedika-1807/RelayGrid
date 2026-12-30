import hmac
import json
import logging
import os
import re
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Annotated, Any, Literal
from uuid import UUID, uuid4

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from opentelemetry.instrumentation.utils import suppress_instrumentation
from opentelemetry.trace import SpanKind
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import String, cast, func, or_, select, text
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app import telemetry
from app.db.database import get_db
from app.db.models import DeliveryAttempt, Event
from app.metrics import (
    EVENTS_INGESTED_TOTAL,
    EVENTS_REPLAYED_TOTAL,
    HTTP_REQUESTS_TOTAL,
    HTTP_REQUEST_DURATION_SECONDS,
    metrics_enabled,
    render_metrics,
)
from app.receiver.console_api import create_console_router
from app.settings import get_settings


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        data = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname.lower(),
            "logger": record.name,
            "message": record.getMessage(),
            **getattr(record, "fields", {}),
        }
        if record.exc_info:
            data["exception"] = self.formatException(record.exc_info)
        return json.dumps(
            data, default=str
        )


_settings = get_settings()

handler = logging.StreamHandler()
handler.setFormatter(JsonFormatter())
logging.basicConfig(level=_settings.log_level, handlers=[handler])
logger = logging.getLogger("relaygrid.api")
MAX_EVENT_PAYLOAD_BYTES = _settings.api.max_event_payload_bytes

TRUTHY_VALUES = {"1", "true", "yes", "on"}


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in TRUTHY_VALUES


def auth_disabled() -> bool:
    return _env_flag("RELAYGRID_AUTH_DISABLED", default=False)


def test_webhook_enabled() -> bool:
    return _env_flag("ENABLE_TEST_WEBHOOK", default=False)


def validate_auth_config() -> None:
    raw_key = os.getenv("RELAYGRID_API_KEY")
    if raw_key is not None and not raw_key.strip():
        if raw_key == "" and auth_disabled():
            return
        raise RuntimeError(
            "RELAYGRID_API_KEY cannot be empty or whitespace. "
            "Set a non-empty key or explicitly set RELAYGRID_AUTH_DISABLED=true for local development."
        )
    if not raw_key and not auth_disabled():
        raise RuntimeError(
            "RELAYGRID_API_KEY must be set unless RELAYGRID_AUTH_DISABLED=true is explicitly enabled for local development."
        )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    validate_auth_config()
    if auth_disabled() and not os.getenv("RELAYGRID_API_KEY"):
        logger.warning("auth_disabled_local_mode")
    yield


telemetry.start("relaygrid-api")
app = FastAPI(
    title="RelayGrid",
    description="Durable webhook event ingestion and delivery",
    version="0.2.0",
    lifespan=lifespan,
    telemetry={
        # An exporter of its own would send every attribute.
        "auto_configure": False,
        # Health checks would be most of the traces.
        "exclude": lambda scope: scope.get("path") in ("/health", "/ready"),
        "logs": False,
        "metrics": False,
        "operation_spans": False,
    },
)
cors_origins = list(_settings.api.cors_origins)


class RequestIdMiddleware:
    def __init__(self, application):
        self.application = application

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.application(scope, receive, send)
            return
        headers = dict(scope.get("headers", []))
        incoming = headers.get(b"x-request-id", b"").decode("latin-1")
        request_id = incoming if re.fullmatch(r"[A-Za-z0-9._:-]{1,64}", incoming) else str(uuid4())
        scope.setdefault("state", {})["request_id"] = request_id

        async def send_with_request_id(message):
            if message["type"] == "http.response.start":
                response_headers = message.setdefault("headers", [])
                if not any(name.lower() == b"x-request-id" for name, _ in response_headers):
                    response_headers.append((b"x-request-id", request_id.encode("ascii")))
            await send(message)

        await self.application(scope, receive, send_with_request_id)


app.add_middleware(RequestIdMiddleware)


class MetricsMiddleware:
    def __init__(self, application):
        self.application = application

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not metrics_enabled():
            await self.application(scope, receive, send)
            return
        started = time.monotonic()
        status_code = 500
        method = scope.get("method", "UNKNOWN")

        async def send_with_status(message):
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
            await send(message)

        try:
            await self.application(scope, receive, send_with_status)
        finally:
            route = scope.get("route")
            route_path = getattr(route, "path", None) or "unmatched"
            duration = max(0.0, time.monotonic() - started)
            HTTP_REQUESTS_TOTAL.labels(
                method=method,
                route=route_path,
                status_code=str(status_code),
            ).inc()
            HTTP_REQUEST_DURATION_SECONDS.labels(
                method=method,
                route=route_path,
            ).observe(duration)
            state = scope.get("state", {})
            if (
                method == "POST"
                and route_path == "/v1/events"
                and not state.get("ingestion_metric_recorded")
            ):
                if 400 <= status_code < 500:
                    EVENTS_INGESTED_TOTAL.labels(outcome="rejected").inc()
                elif status_code >= 500:
                    EVENTS_INGESTED_TOTAL.labels(outcome="error").inc()


app.add_middleware(MetricsMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Idempotency-Key", "X-API-Key", "X-Request-ID"],
    expose_headers=["X-Request-ID"],
)


class EventCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    event_type: str = Field(min_length=1, max_length=255)
    payload: dict[str, Any]

    @field_validator("payload")
    @classmethod
    def enforce_payload_size(cls, payload: dict[str, Any]) -> dict[str, Any]:
        size = len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        if size > MAX_EVENT_PAYLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Event payload exceeds configured size limit")
        return payload


class EventResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    event_type: str
    payload: dict[str, Any]
    status: str
    attempts: int = 0
    created_at: datetime | None = None
    delivered_at: datetime | None = None
    next_attempt_at: datetime | None = None
    last_error: str | None = None
    request_id: str | None = None
    replayed_from_event_id: UUID | None = None


class EventPage(BaseModel):
    items: list[EventResponse]
    total: int
    limit: int
    offset: int
MAX_BATCH_REPLAY_LIMIT = 100


def event_to_response(event: Event) -> EventResponse:
    return EventResponse(
        id=event.id,
        event_type=event.event_type,
        payload=event.payload,
        status=event.status,
        attempts=event.attempts,
        created_at=event.created_at,
        delivered_at=event.delivered_at,
        next_attempt_at=event.next_attempt_at,
        last_error=event.last_error,
        request_id=event.request_id,
        replayed_from_event_id=event.replayed_from_event_id,
    )


class BatchReplayRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    limit: int = Field(ge=1, le=MAX_BATCH_REPLAY_LIMIT)
    event_type: str | None = Field(default=None, min_length=1, max_length=255)
    created_after: datetime | None = None
    created_before: datetime | None = None
    dry_run: bool = False
    skip_already_replayed: bool = True


class BatchReplayResponse(BaseModel):
    dry_run: bool
    matched: int
    replayed: int
    skipped: int
    matched_event_ids: list[UUID]
    replay_event_ids: list[UUID]


class AttemptResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    attempt_number: int
    status: str
    started_at: datetime
    completed_at: datetime | None
    response_status: int | None
    error: str | None
    duration_ms: int | None
    next_retry_at: datetime | None


async def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    expected = os.getenv("RELAYGRID_API_KEY")
    if expected is not None and expected.strip():
        if x_api_key is None or not hmac.compare_digest(
            x_api_key.encode("utf-8"),
            expected.encode("utf-8"),
        ):
            raise HTTPException(status_code=401, detail="Invalid or missing API key")
        return
    if auth_disabled() and expected in (None, ""):
        return
    raise HTTPException(status_code=401, detail="Invalid or missing API key")


def request_id_for(request: Request) -> str:
    if request_id := getattr(request.state, "request_id", None):
        return request_id
    incoming = request.headers.get("x-request-id", "")
    return incoming if re.fullmatch(r"[A-Za-z0-9._:-]{1,64}", incoming) else str(uuid4())


def save_event(db: Session, event: Event, replay_of: Event | None = None) -> None:
    """Store the event with the trace that its deliveries will continue."""
    links = telemetry.links(replay_of.traceparent) if replay_of else []
    with telemetry.span("relaygrid.accept", SpanKind.PRODUCER, links=links) as span:
        event.traceparent = telemetry.traceparent()
        db.add(event)
        db.commit()
        db.refresh(event)
        span.set_attribute("relaygrid.event.id", str(event.id))


@app.get("/health")
def health_check(db: Session = Depends(get_db)):
    try:
        with suppress_instrumentation():
            db.execute(text("SELECT 1"))
    except SQLAlchemyError:
        raise HTTPException(status_code=503, detail="Database unavailable") from None
    return {"status": "healthy", "database": "connected"}


@app.get("/ready")
def readiness_check(db: Session = Depends(get_db)):
    try:
        with suppress_instrumentation():
            db.execute(text("SELECT processing_started_at, traceparent, replayed_from_event_id FROM events LIMIT 1"))
    except SQLAlchemyError:
        raise HTTPException(status_code=503, detail="Database schema unavailable") from None
    return {"status": "ready"}


@app.get("/metrics")
def metrics_endpoint():
    if not metrics_enabled():
        raise HTTPException(status_code=404, detail="Metrics disabled")
    payload, content_type = render_metrics()
    return Response(content=payload, media_type=content_type)


@app.post("/v1/events", response_model=EventResponse, status_code=202)
def create_event(
    event_data: EventCreate,
    request: Request,
    response: Response,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    db: Session = Depends(get_db),
    _: None = Depends(require_api_key),
):
    def schema(value: Event) -> EventResponse:
        return EventResponse(
            id=value.id,
            event_type=value.event_type,
            payload=value.payload,
            status=value.status,
            attempts=value.attempts,
            created_at=value.created_at,
            delivered_at=value.delivered_at,
            next_attempt_at=value.next_attempt_at,
            last_error=value.last_error,
            request_id=value.request_id,
        )

    def record_ingestion(outcome: str) -> None:
        request.state.ingestion_metric_recorded = True
        if metrics_enabled():
            EVENTS_INGESTED_TOTAL.labels(outcome=outcome).inc()

    request_id = request_id_for(request)
    response.headers["X-Request-ID"] = request_id
    if idempotency_key is not None and not re.fullmatch(r"[A-Za-z0-9._:-]{1,255}", idempotency_key):
        record_ingestion("rejected")
        raise HTTPException(status_code=422, detail="Invalid Idempotency-Key")
    if idempotency_key:
        existing = db.scalar(select(Event).where(Event.idempotency_key == idempotency_key))
        if existing:
            response.status_code = 200
            record_ingestion("duplicate")
            return schema(existing)

    event = Event(
        event_type=event_data.event_type,
        payload=event_data.payload,
        idempotency_key=idempotency_key,
        request_id=request_id,
    )
    try:
        save_event(db, event)
    except IntegrityError:
        db.rollback()
        if idempotency_key:
            existing = db.scalar(select(Event).where(Event.idempotency_key == idempotency_key))
            if existing:
                response.status_code = 200
                record_ingestion("duplicate")
                return schema(existing)
        record_ingestion("error")
        logger.exception("event_persist_failed", extra={"fields": {"request_id": request_id}})
        raise HTTPException(status_code=500, detail="Failed to persist event") from None
    except SQLAlchemyError:
        db.rollback()
        record_ingestion("error")
        logger.exception("event_persist_failed", extra={"fields": {"request_id": request_id}})
        raise HTTPException(status_code=500, detail="Failed to persist event") from None

    record_ingestion("accepted")
    logger.info("event_accepted", extra={"fields": {"event_id": str(event.id), "request_id": request_id}})
    return schema(event)


@app.get("/v1/events", response_model=EventPage)
def list_events(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    status: str | None = None,
    event_type: str | None = None,
    q: Annotated[str | None, Query(max_length=255)] = None,
    created_after: Annotated[datetime | None, Query()] = None,
    created_before: Annotated[datetime | None, Query()] = None,
    sort: Annotated[Literal["newest", "oldest", "attempts_desc"], Query()] = "newest",
    db: Session = Depends(get_db),
    _: None = Depends(require_api_key),
):
    if not 1 <= limit <= 200 or offset < 0:
        raise HTTPException(status_code=422, detail="Invalid pagination parameters")
    query = select(Event)
    count_query = select(func.count()).select_from(Event)
    if status:
        query = query.where(Event.status == status)
        count_query = count_query.where(Event.status == status)
    if event_type:
        query = query.where(Event.event_type == event_type)
        count_query = count_query.where(Event.event_type == event_type)
    if q and q.strip():
        escaped = q.strip().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        pattern = f"%{escaped}%"
        predicate = or_(
            Event.event_type.ilike(pattern, escape="\\"),
            Event.request_id.ilike(pattern, escape="\\"),
            cast(Event.id, String).ilike(pattern, escape="\\"),
        )
        query = query.where(predicate)
        count_query = count_query.where(predicate)
    if created_after is not None:
        query = query.where(Event.created_at >= created_after)
        count_query = count_query.where(Event.created_at >= created_after)
    if created_before is not None:
        query = query.where(Event.created_at <= created_before)
        count_query = count_query.where(Event.created_at <= created_before)

    if sort == "oldest":
        ordering = (Event.created_at.asc(), Event.id.asc())
    elif sort == "attempts_desc":
        ordering = (Event.attempts.desc(), Event.created_at.desc(), Event.id.desc())
    else:
        ordering = (Event.created_at.desc(), Event.id.desc())

    items = db.scalars(query.order_by(*ordering).limit(limit).offset(offset)).all()
    return EventPage(
        items=[
            EventResponse(
                id=event.id,
                event_type=event.event_type,
                payload=event.payload,
                status=event.status,
                attempts=event.attempts,
                created_at=event.created_at,
                delivered_at=event.delivered_at,
                next_attempt_at=event.next_attempt_at,
                last_error=event.last_error,
                request_id=event.request_id,
            )
            for event in items
        ],
        total=db.scalar(count_query) or 0,
        limit=limit,
        offset=offset,
    )


@app.get("/v1/events/{event_id}", response_model=EventResponse)
def get_event(event_id: UUID, db: Session = Depends(get_db), _: None = Depends(require_api_key)):
    event = db.get(Event, event_id)
    if event is None:
        raise HTTPException(status_code=404, detail="Event not found")
    return EventResponse(
        id=event.id,
        event_type=event.event_type,
        payload=event.payload,
        status=event.status,
        attempts=event.attempts,
        created_at=event.created_at,
        delivered_at=event.delivered_at,
        next_attempt_at=event.next_attempt_at,
        last_error=event.last_error,
        request_id=event.request_id,
    )


@app.get("/v1/events/{event_id}/attempts", response_model=list[AttemptResponse])
def list_attempts(event_id: UUID, db: Session = Depends(get_db), _: None = Depends(require_api_key)):
    if db.get(Event, event_id) is None:
        raise HTTPException(status_code=404, detail="Event not found")
    attempts = db.scalars(
        select(DeliveryAttempt).where(DeliveryAttempt.event_id == event_id).order_by(DeliveryAttempt.attempt_number)
    ).all()
    return [
        AttemptResponse(
            id=attempt.id,
            attempt_number=attempt.attempt_number,
            status=attempt.status,
            started_at=attempt.started_at,
            completed_at=attempt.completed_at,
            response_status=attempt.response_status,
            error=attempt.error,
            duration_ms=attempt.duration_ms,
            next_retry_at=attempt.next_retry_at,
        )
        for attempt in attempts
    ]


@app.post("/v1/events/replay-failed", response_model=BatchReplayResponse, status_code=202)
def replay_failed_events(
    body: BatchReplayRequest,
    request: Request,
    response: Response,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    db: Session = Depends(get_db),
    _: None = Depends(require_api_key),
):
    request_id = request_id_for(request)
    response.headers["X-Request-ID"] = request_id

    if idempotency_key is not None and not re.fullmatch(r"[A-Za-z0-9._:-]{1,180}", idempotency_key):
        raise HTTPException(status_code=422, detail="Invalid Idempotency-Key")

    if body.created_after and body.created_before and body.created_after > body.created_before:
        raise HTTPException(status_code=422, detail="created_after must be earlier than or equal to created_before")

    try:
        query = select(Event).where(Event.status == "failed")
        if body.event_type:
            query = query.where(Event.event_type == body.event_type)
        if body.created_after is not None:
            query = query.where(Event.created_at >= body.created_after)
        if body.created_before is not None:
            query = query.where(Event.created_at <= body.created_before)

        query = query.order_by(Event.created_at.asc(), Event.id.asc()).limit(body.limit)
        if not body.dry_run and db.bind and db.bind.dialect.name == "postgresql":
            query = query.with_for_update(skip_locked=True)

        candidates = db.scalars(query).all()
        matched_ids = [event.id for event in candidates]

        if body.dry_run:
            response.status_code = 200
            if metrics_enabled():
                EVENTS_REPLAYED_TOTAL.labels(outcome="dry_run").inc()
            logger.info(
                "batch_replay_dry_run",
                extra={
                    "fields": {
                        "request_id": request_id,
                        "dry_run": True,
                        "matched": len(matched_ids),
                        "replayed": 0,
                        "skipped": 0,
                    }
                },
            )
            return BatchReplayResponse(
                dry_run=True,
                matched=len(matched_ids),
                replayed=0,
                skipped=0,
                matched_event_ids=matched_ids,
                replay_event_ids=[],
            )

        replayed_ids: list[UUID] = []
        skipped = 0

        existing_replayed_sources: set[UUID] = set()
        if body.skip_already_replayed and matched_ids:
            existing_rows = db.scalars(
                select(Event.replayed_from_event_id).where(
                    Event.replayed_from_event_id.in_(matched_ids)
                )
            ).all()
            existing_replayed_sources = {eid for eid in existing_rows if eid is not None}

        for original in candidates:
            if body.skip_already_replayed and original.id in existing_replayed_sources:
                skipped += 1
                continue

            derived_key = f"{idempotency_key}:{original.id}" if idempotency_key else None
            if derived_key:
                existing_key = db.scalar(select(Event.id).where(Event.idempotency_key == derived_key))
                if existing_key is not None:
                    skipped += 1
                    continue

            replay = Event(
                event_type=original.event_type,
                payload=original.payload,
                request_id=request_id,
                idempotency_key=derived_key,
                replayed_from_event_id=original.id,
            )
            links = telemetry.links(original.traceparent)
            with telemetry.span("relaygrid.accept", SpanKind.PRODUCER, links=links) as span:
                replay.traceparent = telemetry.traceparent()
                db.add(replay)
                try:
                    db.flush()
                except IntegrityError:
                    db.rollback()
                    skipped += 1
                    continue
                span.set_attribute("relaygrid.event.id", str(replay.id))
                replayed_ids.append(replay.id)

        db.commit()

    except SQLAlchemyError:
        db.rollback()
        if metrics_enabled():
            EVENTS_REPLAYED_TOTAL.labels(outcome="error").inc()
        logger.exception("batch_replay_failed", extra={"fields": {"request_id": request_id}})
        raise HTTPException(status_code=500, detail="Failed to replay failed events") from None

    if metrics_enabled():
        if replayed_ids:
            EVENTS_REPLAYED_TOTAL.labels(outcome="accepted").inc(len(replayed_ids))
        if skipped:
            EVENTS_REPLAYED_TOTAL.labels(outcome="skipped").inc(skipped)

    logger.info(
        "batch_replay_completed",
        extra={
            "fields": {
                "request_id": request_id,
                "dry_run": False,
                "matched": len(matched_ids),
                "replayed": len(replayed_ids),
                "skipped": skipped,
                "replay_event_ids": [str(eid) for eid in replayed_ids],
            }
        },
    )
    return BatchReplayResponse(
        dry_run=False,
        matched=len(matched_ids),
        replayed=len(replayed_ids),
        skipped=skipped,
        matched_event_ids=matched_ids,
        replay_event_ids=replayed_ids,
    )


@app.post("/v1/events/{event_id}/replay", response_model=EventResponse, status_code=202)
def replay_event(
    event_id: UUID,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
    _: None = Depends(require_api_key),
):
    original = db.get(Event, event_id)
    if original is None:
        if metrics_enabled():
            EVENTS_REPLAYED_TOTAL.labels(outcome="not_found").inc()
        raise HTTPException(status_code=404, detail="Event not found")
    request_id = request_id_for(request)
    response.headers["X-Request-ID"] = request_id
    replay = Event(
        event_type=original.event_type,
        payload=original.payload,
        request_id=request_id,
        replayed_from_event_id=original.id,
    )
    save_event(db, replay, replay_of=original)
    if metrics_enabled():
        EVENTS_REPLAYED_TOTAL.labels(outcome="accepted").inc()
    return event_to_response(replay)


@app.post("/webhooks/test")
def test_webhook(payload: dict[str, Any]):
    if not test_webhook_enabled():
        raise HTTPException(status_code=404, detail="Not Found")
    return {"received": True, "message": "Webhook successfully delivered"}


app.include_router(
    create_console_router(
        auth_dependency=require_api_key,
        test_webhook_flag=test_webhook_enabled,
    )
)
