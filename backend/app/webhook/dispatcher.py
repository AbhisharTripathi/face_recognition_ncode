"""Non-blocking webhook delivery with bounded retries. Never sends embeddings."""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
from datetime import datetime, timezone
from typing import Any, Protocol
from uuid import uuid4

import httpx

from app.config import Settings
from app.db.sqlite import Database

logger = logging.getLogger(__name__)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class WebhookDispatcher(Protocol):
    def enqueue(self, event: dict[str, Any]) -> str: ...


class HttpWebhookDispatcher:
    def __init__(self, db: Database, settings: Settings) -> None:
        self.db = db
        self.settings = settings

    def enqueue(self, event: dict[str, Any]) -> str:
        """Create the delivery row after the event is committed; never blocks on HTTP."""
        delivery_id = uuid4().hex
        url = self.settings.webhook_url
        if not url:
            logger.warning(
                "WEBHOOK_URL is not configured; event %s stays pending (log only)",
                event.get("event_id"),
            )
            self.db.insert_delivery(delivery_id, str(event["event_id"]), "")
            self.db.update_delivery(
                delivery_id,
                status="pending",
                attempts=0,
                last_error="WEBHOOK_URL not configured",
            )
        else:
            self.db.insert_delivery(delivery_id, str(event["event_id"]), url)
        return delivery_id

    async def deliver(self, delivery_id: str, payload: dict[str, Any]) -> None:
        """Run from a FastAPI background task, after the identify response is sent."""
        if not self.settings.webhook_url:
            logger.info("webhook payload (no URL configured): %s", json.dumps(payload, sort_keys=True))
            return

        body = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        headers = {"Content-Type": "application/json", "X-Event-Id": str(payload["event_id"])}
        if self.settings.webhook_secret:
            digest = hmac.new(
                self.settings.webhook_secret.encode("utf-8"), body, hashlib.sha256
            ).hexdigest()
            headers["X-Signature"] = f"sha256={digest}"

        timeout = max(0.1, self.settings.webhook_timeout_ms / 1000.0)
        attempts = 0
        last_error: str | None = None
        max_attempts = max(1, self.settings.webhook_max_retries)
        async with httpx.AsyncClient(timeout=timeout) as client:
            for attempt in range(1, max_attempts + 1):
                attempts = attempt
                try:
                    response = await client.post(
                        self.settings.webhook_url, content=body, headers=headers
                    )
                    if 200 <= response.status_code < 300:
                        self.db.update_delivery(
                            delivery_id,
                            status="delivered",
                            attempts=attempts,
                            last_error=None,
                            delivered_at=utc_now(),
                        )
                        return
                    last_error = f"HTTP {response.status_code}: {response.text[:300]}"
                except Exception as exc:  # network errors are retried, not raised to caller
                    last_error = f"{type(exc).__name__}: {exc}"
                if attempt < max_attempts:
                    delay = min(
                        self.settings.webhook_backoff_base_seconds * (2 ** (attempt - 1)), 30.0
                    )
                    await asyncio.sleep(delay)
        self.db.update_delivery(
            delivery_id, status="failed", attempts=attempts, last_error=last_error
        )
        logger.error("webhook %s failed after %d attempts: %s", delivery_id, attempts, last_error)
