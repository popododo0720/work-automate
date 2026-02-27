"""Main FastAPI application for the Agent Server.

This is the core agent execution server that:
1. Receives task requests from the Controller via HMAC-authenticated HTTP
2. Reads context from the Redis blackboard (previous agent findings)
3. Builds a structured prompt using prompt_builder
4. Executes Claude Code or Codex CLI via asyncio subprocess
5. Parses the result using result_parser
6. Writes the result back to the Redis blackboard with optimistic locking
7. Returns the structured response to the Controller

Each agent server instance runs as an independent FastAPI process on bare-metal,
communicating with a shared Redis instance for blackboard state.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import os
import secrets
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncGenerator

from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, Field
from redis.asyncio import Redis
from redis.exceptions import ConnectionError as RedisConnectionError, WatchError

from health import ActiveTaskCounter, build_health_status, get_current_load
from prompt_builder import build_prompt
from result_parser import ParsedResult, parse_claude_output, parse_codex_output

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

# ---------------------------------------------------------------------------
# Configuration from environment
# ---------------------------------------------------------------------------

REDIS_URL: str = os.environ.get("REDIS_URL", "redis://localhost:6379")
HMAC_SECRET: bytes = os.environ.get("HMAC_SECRET", "dev-secret-change-me").encode()
TIMESTAMP_TOLERANCE_SECS: int = 30
EXCLUDE_PATHS: set[str] = {"/health", "/metrics", "/docs", "/openapi.json"}
MAX_CONCURRENT_TASKS: int = int(os.environ.get("MAX_CONCURRENT_TASKS", "4"))
DEFAULT_BACKEND: str = os.environ.get("DEFAULT_BACKEND", "claude_code")


# ---------------------------------------------------------------------------
# Pydantic v2 models
# ---------------------------------------------------------------------------


class TaskRequest(BaseModel):
    """Incoming task request from the Controller.

    Matches the shared interface contract:
    POST /task with JSON body containing task_id, agent_role, agent_id,
    repo_path, timeout, and params.
    """

    task_id: str = Field(
        description="Unique task identifier assigned by the Controller.",
    )
    agent_role: str = Field(
        description="Step ID in the workflow DAG (e.g. 'analyze', 'review').",
    )
    agent_id: str = Field(
        description="Agent name (e.g. 'code_analyzer', 'code_reviewer').",
    )
    repo_path: str | None = Field(
        default=None,
        description="Filesystem path to the repository for code-aware agents.",
    )
    timeout: int = Field(
        default=300,
        ge=10,
        le=3600,
        description="Maximum execution time in seconds for the agent subprocess.",
    )
    params: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional parameters for the agent (role-specific).",
    )


class TaskResponse(BaseModel):
    """Response from the agent execution endpoint."""

    status: str = Field(
        description="Execution status: 'done', 'timeout', or 'error'.",
    )
    result: dict[str, Any] | None = Field(
        default=None,
        description="Parsed LLM output when status is 'done'.",
    )
    error: str | None = Field(
        default=None,
        description="Error message when status is 'timeout' or 'error'.",
    )


# ---------------------------------------------------------------------------
# Subprocess execution
# ---------------------------------------------------------------------------


@dataclass
class SubprocessResult:
    """Result from executing a Claude Code or Codex CLI subprocess."""

    stdout: str
    stderr: str
    returncode: int
    timed_out: bool


async def run_agent_async(
    prompt: str,
    repo_path: str | None,
    timeout: int = 300,
    backend: str = "claude_code",
) -> SubprocessResult:
    """Execute an LLM agent via CLI subprocess.

    Spawns the appropriate CLI tool (Claude Code or Codex) as an async
    subprocess, captures stdout/stderr, and enforces a timeout.

    On timeout, the process is killed and waited on to prevent zombie processes.

    Args:
        prompt: The fully constructed prompt string.
        repo_path: Working directory for the subprocess (repository path).
            If None, uses the current working directory.
        timeout: Maximum seconds to wait for the process to complete.
        backend: CLI backend to use — "claude_code" or "codex".

    Returns:
        A SubprocessResult with stdout, stderr, return code, and timeout flag.
    """
    if backend == "claude_code":
        cmd = ["claude", "-p", prompt, "--output-format", "json"]
    elif backend == "codex":
        cmd = ["codex", "--prompt", prompt, "--output-format", "json"]
    else:
        logger.error("Unknown backend: %s, falling back to claude_code", backend)
        cmd = ["claude", "-p", prompt, "--output-format", "json"]

    cwd = repo_path if repo_path and os.path.isdir(repo_path) else None

    logger.info(
        "Spawning %s subprocess: backend=%s, timeout=%ds, cwd=%s",
        cmd[0],
        backend,
        timeout,
        cwd or "(default)",
    )

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=cwd,
        )
    except FileNotFoundError:
        error_msg = f"CLI binary '{cmd[0]}' not found. Is {backend} installed?"
        logger.error(error_msg)
        return SubprocessResult(
            stdout="",
            stderr=error_msg,
            returncode=-1,
            timed_out=False,
        )
    except OSError as exc:
        error_msg = f"Failed to spawn subprocess: {exc}"
        logger.error(error_msg)
        return SubprocessResult(
            stdout="",
            stderr=error_msg,
            returncode=-1,
            timed_out=False,
        )

    try:
        stdout_bytes, stderr_bytes = await asyncio.wait_for(
            proc.communicate(),
            timeout=timeout,
        )
        return SubprocessResult(
            stdout=stdout_bytes.decode(errors="replace"),
            stderr=stderr_bytes.decode(errors="replace"),
            returncode=proc.returncode or 0,
            timed_out=False,
        )
    except asyncio.TimeoutError:
        logger.warning(
            "Agent subprocess timed out after %ds (pid=%d), killing",
            timeout,
            proc.pid,
        )
        proc.kill()
        await proc.wait()
        return SubprocessResult(
            stdout="",
            stderr=f"Process timed out after {timeout}s",
            returncode=-1,
            timed_out=True,
        )


# ---------------------------------------------------------------------------
# Blackboard (Redis direct operations)
# ---------------------------------------------------------------------------


async def blackboard_read_context(redis_client: Redis, task_id: str) -> dict[str, Any]:
    """Read the context for a task from the Redis blackboard.

    Retrieves previous agent results, original task input, and workflow state.

    Args:
        redis_client: Async Redis client instance.
        task_id: The task identifier.

    Returns:
        A dict with keys: previous_findings, task_input, workflow_state.
    """
    try:
        results_raw = await redis_client.hgetall(f"task:{task_id}:results")  # pyright: ignore[reportGeneralTypeIssues]
        previous_findings: dict[str, Any] = {}
        for key_bytes, value_bytes in results_raw.items():
            key = (
                key_bytes.decode("utf-8") if isinstance(key_bytes, bytes) else key_bytes
            )
            try:
                value = json.loads(
                    value_bytes.decode("utf-8")
                    if isinstance(value_bytes, bytes)
                    else value_bytes
                )
            except (json.JSONDecodeError, UnicodeDecodeError):
                value = value_bytes
            previous_findings[key] = value

        task_input_raw = await redis_client.get(f"task:{task_id}:input")
        task_input: str | None = None
        if task_input_raw is not None:
            task_input = (
                task_input_raw.decode("utf-8")
                if isinstance(task_input_raw, bytes)
                else task_input_raw
            )

        workflow_state_raw = await redis_client.get(f"task:{task_id}:state")
        workflow_state: str | None = None
        if workflow_state_raw is not None:
            workflow_state = (
                workflow_state_raw.decode("utf-8")
                if isinstance(workflow_state_raw, bytes)
                else workflow_state_raw
            )

        return {
            "previous_findings": previous_findings,
            "task_input": task_input,
            "workflow_state": workflow_state,
        }

    except RedisConnectionError as exc:
        logger.error(
            "Redis connection failed reading context for task %s: %s", task_id, exc
        )
        return {
            "previous_findings": {},
            "task_input": None,
            "workflow_state": None,
        }


async def blackboard_write_result(
    redis_client: Redis,
    task_id: str,
    agent_role: str,
    agent_id: str,
    value: dict[str, Any],
    max_retries: int = 10,
) -> dict[str, Any]:
    """Write an agent result to the Redis blackboard with optimistic locking.

    Uses WATCH/MULTI/EXEC to ensure atomic writes. If another agent modifies
    the same key concurrently, retries with exponential backoff.

    Args:
        redis_client: Async Redis client instance.
        task_id: The task identifier.
        agent_role: The agent role key to write under (e.g. "analyze").
        agent_id: The agent identifier for audit trail.
        value: The result data to store.
        max_retries: Maximum number of retry attempts on conflict.

    Returns:
        The entry dict that was written.

    Raises:
        RuntimeError: If all retry attempts are exhausted.
    """
    from datetime import datetime, timezone

    result_key = f"task:{task_id}:results"

    for attempt in range(max_retries):
        try:
            async with redis_client.pipeline(transaction=False) as pipe:
                await pipe.watch(result_key)

                raw = await pipe.hget(result_key, agent_role)  # pyright: ignore[reportGeneralTypeIssues]
                current: dict[str, Any] = {}
                if raw:
                    raw_str = raw.decode("utf-8") if isinstance(raw, bytes) else raw
                    try:
                        current = json.loads(raw_str)
                    except json.JSONDecodeError:
                        current = {}
                current_version = current.get("version", 0)

                entry = {
                    "data": value,
                    "agent": agent_id,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "version": current_version + 1,
                }

                pipe.multi()
                pipe.hset(result_key, agent_role, json.dumps(entry, default=str))
                await pipe.execute()

            await redis_client.publish(
                f"task:{task_id}:events",
                json.dumps(
                    {
                        "type": "state_change",
                        "key": agent_role,
                        "agent": agent_id,
                    }
                ),
            )

            logger.info(
                "Wrote result to blackboard: task=%s, role=%s, agent=%s, version=%d",
                task_id,
                agent_role,
                agent_id,
                entry["version"],
            )
            return entry

        except WatchError:
            backoff = 0.01 * (2 ** min(attempt, 6))
            logger.warning(
                "WatchError on blackboard write (attempt %d/%d), retrying in %.3fs",
                attempt + 1,
                max_retries,
                backoff,
            )
            await asyncio.sleep(backoff)
            continue

        except RedisConnectionError as exc:
            logger.error("Redis connection failed writing result: %s", exc)
            raise

    raise RuntimeError(
        f"Blackboard write failed after {max_retries} retries: "
        f"task={task_id}, role={agent_role}, agent={agent_id}"
    )


# ---------------------------------------------------------------------------
# HMAC verification
# ---------------------------------------------------------------------------


async def verify_hmac_signature(request: Request) -> None:
    """Verify HMAC-SHA256 signature on incoming requests.

    Signature target: "{timestamp}\\n{method}\\n{path}\\n{body}"
    Headers: X-Timestamp, X-Signature

    Excludes health check and documentation paths from verification.

    Args:
        request: The incoming FastAPI request.

    Raises:
        HTTPException: 400 if timestamp is invalid or expired.
        HTTPException: 403 if signature does not match.
    """
    if request.url.path in EXCLUDE_PATHS:
        return

    timestamp_str = request.headers.get("X-Timestamp", "")
    received_sig = request.headers.get("X-Signature", "")

    if not timestamp_str or not received_sig:
        raise HTTPException(
            status_code=403,
            detail="Missing authentication headers (X-Timestamp, X-Signature)",
        )

    try:
        ts = int(timestamp_str)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid timestamp format")

    if abs(time.time() - ts) > TIMESTAMP_TOLERANCE_SECS:
        raise HTTPException(
            status_code=400,
            detail=f"Request expired (timestamp drift > {TIMESTAMP_TOLERANCE_SECS}s)",
        )

    body = await request.body()
    signed_payload = (
        f"{timestamp_str}\n{request.method}\n{request.url.path}\n".encode() + body
    )

    expected = hmac.new(HMAC_SECRET, signed_payload, hashlib.sha256).hexdigest()

    if not secrets.compare_digest(expected.encode(), received_sig.encode()):
        raise HTTPException(status_code=403, detail="Invalid HMAC signature")


# ---------------------------------------------------------------------------
# FastAPI application with lifespan
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan handler.

    Initializes:
    - Redis connection with health check
    - Active task counter
    - psutil CPU sampling (first call initializes baseline)

    Cleans up Redis connection on shutdown.
    """
    import psutil

    psutil.cpu_percent(interval=None)

    redis_client = Redis.from_url(
        REDIS_URL,
        decode_responses=False,
        health_check_interval=30,
        socket_connect_timeout=5,
        socket_timeout=5,
        retry_on_timeout=True,
    )

    try:
        await redis_client.ping()  # pyright: ignore[reportGeneralTypeIssues]
        logger.info("Redis connection established: %s", REDIS_URL)
    except RedisConnectionError:
        logger.warning(
            "Redis not available at startup (%s). Will retry on requests.",
            REDIS_URL,
        )

    task_counter = ActiveTaskCounter(max_tasks=MAX_CONCURRENT_TASKS)

    app.state.redis = redis_client
    app.state.task_counter = task_counter

    logger.info(
        "Agent server started: max_concurrent_tasks=%d, backend=%s",
        MAX_CONCURRENT_TASKS,
        DEFAULT_BACKEND,
    )

    yield

    await redis_client.aclose()
    logger.info("Agent server shutdown complete.")


app = FastAPI(
    title="Agent Server",
    description="LLM agent execution server for the work automation platform.",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# HMAC middleware
# ---------------------------------------------------------------------------


@app.middleware("http")
async def hmac_middleware(request: Request, call_next: Any) -> Response:
    """Middleware that verifies HMAC signatures on all non-excluded requests."""
    try:
        await verify_hmac_signature(request)
    except HTTPException as exc:
        return Response(
            content=json.dumps({"detail": exc.detail}),
            status_code=exc.status_code,
            media_type="application/json",
        )
    return await call_next(request)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.post("/task", response_model=TaskResponse)
async def execute_task(request: Request, task: TaskRequest) -> TaskResponse:
    """Execute an agent task.

    Full execution pipeline:
    1. Check server capacity
    2. Read context from blackboard (Redis)
    3. Build prompt via prompt_builder
    4. Execute CLI subprocess (Claude Code / Codex)
    5. Parse result via result_parser
    6. Write result to blackboard (Redis, with optimistic locking)
    7. Return structured response

    Args:
        request: The raw FastAPI request (for accessing app state).
        task: The validated task request body.

    Returns:
        A TaskResponse with status, result, and optional error.
    """
    redis_client: Redis = request.app.state.redis
    task_counter: ActiveTaskCounter = request.app.state.task_counter

    if task_counter.is_at_capacity():
        logger.warning(
            "Server at capacity (%d/%d), rejecting task %s",
            task_counter.count,
            task_counter.max_tasks,
            task.task_id,
        )
        return TaskResponse(
            status="error",
            error=f"Server at capacity ({task_counter.count}/{task_counter.max_tasks} tasks)",
        )

    await task_counter.increment()
    try:
        return await _execute_task_inner(redis_client, task)
    finally:
        await task_counter.decrement()


async def _execute_task_inner(redis_client: Redis, task: TaskRequest) -> TaskResponse:
    """Inner task execution logic, separated for clean error handling.

    Args:
        redis_client: Async Redis client.
        task: Validated task request.

    Returns:
        TaskResponse with execution results.
    """
    logger.info(
        "Executing task: task_id=%s, agent_role=%s, agent_id=%s, timeout=%ds",
        task.task_id,
        task.agent_role,
        task.agent_id,
        task.timeout,
    )

    try:
        context = await blackboard_read_context(redis_client, task.task_id)
    except Exception as exc:
        logger.error("Failed to read blackboard context: %s", exc)
        context = {
            "previous_findings": {},
            "task_input": None,
            "workflow_state": None,
        }

    prompt = build_prompt(task, context)

    backend = task.params.get("backend", DEFAULT_BACKEND)
    result = await run_agent_async(
        prompt=prompt,
        repo_path=task.repo_path,
        timeout=task.timeout,
        backend=backend,
    )

    if result.timed_out:
        logger.warning(
            "Task %s timed out after %ds",
            task.task_id,
            task.timeout,
        )
        return TaskResponse(
            status="timeout",
            error=f"Agent execution timed out after {task.timeout}s",
        )

    if result.returncode != 0:
        error_detail = (
            result.stderr[:500]
            if result.stderr
            else f"Process exited with code {result.returncode}"
        )
        logger.error(
            "Task %s failed: returncode=%d, stderr=%s",
            task.task_id,
            result.returncode,
            error_detail,
        )
        return TaskResponse(
            status="error",
            error=error_detail,
        )

    if backend == "codex":
        parsed: ParsedResult = parse_codex_output(result.stdout)
    else:
        parsed = parse_claude_output(result.stdout)

    content: dict[str, Any]
    if isinstance(parsed.content, dict):
        content = parsed.content
    else:
        content = {"raw_text": parsed.content}

    if parsed.usage:
        content["_usage"] = {
            "input_tokens": parsed.usage.input_tokens,
            "output_tokens": parsed.usage.output_tokens,
            "cache_read_tokens": parsed.usage.cache_read_tokens,
        }
    if parsed.model:
        content["_model"] = parsed.model
    if parsed.cost_usd is not None:
        content["_cost_usd"] = parsed.cost_usd

    try:
        await blackboard_write_result(
            redis_client=redis_client,
            task_id=task.task_id,
            agent_role=task.agent_role,
            agent_id=task.agent_id,
            value=content,
        )
    except RedisConnectionError as exc:
        logger.error(
            "Failed to write result to blackboard (Redis unavailable): %s",
            exc,
        )
    except RuntimeError as exc:
        logger.error("Blackboard write exhausted retries: %s", exc)

    logger.info("Task %s completed successfully", task.task_id)
    return TaskResponse(status="done", result=content)


@app.get("/health")
async def health_check(request: Request) -> dict[str, Any]:
    """Health check endpoint (no authentication required).

    Returns server status, system resource metrics, and active task count.
    Used by the Controller's health check monitor for load balancing and
    fallback routing decisions.

    Returns:
        A dict with 'status' and 'load' keys.
    """
    task_counter: ActiveTaskCounter = request.app.state.task_counter
    health = build_health_status(task_counter)

    redis_client: Redis = request.app.state.redis
    redis_ok = False
    try:
        await redis_client.ping()  # pyright: ignore[reportGeneralTypeIssues]
        redis_ok = True
    except Exception:
        pass

    return {
        "status": health.status,
        "load": {
            "cpu_percent": health.cpu_percent,
            "memory_percent": health.memory_percent,
            "active_tasks": health.active_tasks,
            "max_tasks": health.max_tasks,
        },
        "redis_connected": redis_ok,
    }
