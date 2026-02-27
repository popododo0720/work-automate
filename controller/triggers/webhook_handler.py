"""GitHub webhook handler with signature verification and event parsing.

Handles incoming GitHub webhook events (pull_request, push, etc.),
verifies HMAC-SHA256 signatures, and extracts structured PR event data.
"""

import hashlib
import hmac
import logging
import secrets
from dataclasses import dataclass
from typing import Any

from fastapi import HTTPException, Request

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PREvent:
    """Parsed GitHub Pull Request event.

    Attributes:
        repo: Full repository name (e.g., 'owner/repo').
        pr_number: Pull request number.
        action: Event action (e.g., 'opened', 'synchronize', 'closed').
        head_sha: SHA of the head commit on the PR branch.
        base_branch: Target branch for the PR merge.
        author: GitHub username of the PR author.
    """

    repo: str
    pr_number: int
    action: str
    head_sha: str
    base_branch: str
    author: str


async def verify_github_signature(request: Request, secret: str) -> bytes:
    """Verify the GitHub webhook HMAC-SHA256 signature.

    GitHub sends a signature in the X-Hub-Signature-256 header computed
    as HMAC-SHA256 of the request body using the webhook secret.

    Args:
        request: FastAPI Request object.
        secret: GitHub webhook secret string.

    Returns:
        Raw request body bytes (for subsequent parsing).

    Raises:
        HTTPException(400): Missing signature header.
        HTTPException(403): Signature mismatch.
    """
    signature_header = request.headers.get("X-Hub-Signature-256", "")
    if not signature_header:
        logger.warning("Missing X-Hub-Signature-256 header from GitHub webhook")
        raise HTTPException(
            status_code=400,
            detail="Missing X-Hub-Signature-256 header",
        )

    body = await request.body()

    # Compute expected signature
    expected_sig = (
        "sha256="
        + hmac.new(
            secret.encode(),
            body,
            hashlib.sha256,
        ).hexdigest()
    )

    # Constant-time comparison to prevent timing attacks
    if not secrets.compare_digest(expected_sig.encode(), signature_header.encode()):
        logger.warning(
            "Invalid GitHub webhook signature from %s",
            request.client.host if request.client else "unknown",
        )
        raise HTTPException(
            status_code=403,
            detail="Invalid webhook signature",
        )

    logger.debug("GitHub webhook signature verified")
    return body


def parse_pr_event(payload: dict[str, Any]) -> PREvent:
    """Parse a GitHub pull_request webhook payload into a PREvent.

    Args:
        payload: Parsed JSON body of the GitHub webhook.

    Returns:
        Structured PREvent dataclass.

    Raises:
        ValueError: If the payload is missing required fields.
    """
    try:
        pr_data = payload["pull_request"]
        event = PREvent(
            repo=payload["repository"]["full_name"],
            pr_number=pr_data["number"],
            action=payload["action"],
            head_sha=pr_data["head"]["sha"],
            base_branch=pr_data["base"]["ref"],
            author=pr_data["user"]["login"],
        )
        logger.info(
            "Parsed PR event: %s #%d (%s) by %s [%s -> %s]",
            event.repo,
            event.pr_number,
            event.action,
            event.author,
            event.head_sha[:8],
            event.base_branch,
        )
        return event
    except KeyError as exc:
        msg = f"Missing required field in PR webhook payload: {exc}"
        logger.error(msg)
        raise ValueError(msg) from exc
