"""HMAC-SHA256 request signing and verification middleware for FastAPI.

Provides mutual authentication between Controller and Agent servers.
All inter-service HTTP requests are signed with a shared secret.
Replay attacks are mitigated via timestamp validation.
"""

import hashlib
import hmac
import logging
import os
import secrets
import time

from fastapi import HTTPException, Request

logger = logging.getLogger(__name__)

SHARED_SECRET: bytes = os.environ.get("HMAC_SECRET", "dev-secret-change-me").encode()
TIMESTAMP_TOLERANCE_SECS: int = 30
EXCLUDE_PATHS: set[str] = {"/health", "/metrics"}


async def verify_hmac_signature(request: Request) -> None:
    """FastAPI dependency that verifies HMAC-SHA256 request signatures.

    Signature payload format: "{timestamp}\\n{method}\\n{path}\\n{body}"
    Required headers: X-Timestamp, X-Signature

    Raises:
        HTTPException(400): Invalid or missing timestamp, or request expired.
        HTTPException(403): Signature mismatch.
    """
    if request.url.path in EXCLUDE_PATHS:
        return

    timestamp_str = request.headers.get("X-Timestamp", "")
    received_sig = request.headers.get("X-Signature", "")

    if not timestamp_str or not received_sig:
        logger.warning(
            "Missing auth headers from %s %s",
            request.method,
            request.url.path,
        )
        raise HTTPException(status_code=400, detail="Missing authentication headers")

    # 1. Replay prevention — validate timestamp freshness
    try:
        ts = int(timestamp_str)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid timestamp")

    if abs(time.time() - ts) > TIMESTAMP_TOLERANCE_SECS:
        logger.warning(
            "Expired request: timestamp=%s, drift=%.1fs",
            timestamp_str,
            abs(time.time() - ts),
        )
        raise HTTPException(status_code=400, detail="Request expired")

    # 2. Reconstruct signed payload
    body = await request.body()
    signed_payload = (
        f"{timestamp_str}\n{request.method}\n{request.url.path}\n".encode() + body
    )

    # 3. Compute expected signature
    expected = hmac.new(SHARED_SECRET, signed_payload, hashlib.sha256).hexdigest()

    # 4. Constant-time comparison — prevents timing attacks
    if not secrets.compare_digest(expected.encode(), received_sig.encode()):
        logger.warning(
            "Invalid signature for %s %s from %s",
            request.method,
            request.url.path,
            request.client.host if request.client else "unknown",
        )
        raise HTTPException(status_code=403, detail="Invalid signature")

    logger.debug("HMAC verified: %s %s", request.method, request.url.path)


def sign_request(method: str, path: str, body: bytes) -> dict[str, str]:
    """Generate HMAC-SHA256 authentication headers for outgoing requests.

    Args:
        method: HTTP method (GET, POST, etc.).
        path: Request path (e.g., "/task").
        body: Raw request body bytes.

    Returns:
        Dictionary with X-Timestamp and X-Signature headers.
    """
    ts = str(int(time.time()))
    payload = f"{ts}\n{method}\n{path}\n".encode() + body
    sig = hmac.new(SHARED_SECRET, payload, hashlib.sha256).hexdigest()
    return {"X-Timestamp": ts, "X-Signature": sig}
