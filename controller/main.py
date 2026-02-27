"""FastAPI application — gateway and orchestrator entry point.

Provides the HTTP API for the work automation platform controller:
webhook ingestion, manual triggers, health checks, and task status.
"""

import json
import logging
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncGenerator

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from redis.asyncio import Redis

from controller.agent_registry import AgentRegistry
from controller.auth import verify_hmac_signature
from controller.blackboard import Blackboard
from controller.outputs.github_action import (
    format_review_results,
    post_review_comment,
    update_pr_status,
)
from controller.rate_limiter import RateLimiter
from controller.triggers.webhook_handler import (
    parse_pr_event,
    verify_github_signature,
)
from controller.workflow_engine import WorkflowEngine

logger = logging.getLogger(__name__)

# Configuration from environment
REDIS_URL: str = os.environ.get("REDIS_URL", "redis://localhost:6379")
AGENT_CONFIG_PATH: str = os.environ.get("AGENT_CONFIG", "/config/agents.yaml")
WORKFLOW_DIR: str = os.environ.get("WORKFLOW_DIR", "/workflows")
GITHUB_WEBHOOK_SECRET: str = os.environ.get("GITHUB_WEBHOOK_SECRET", "")
GITHUB_TOKEN: str = os.environ.get("GITHUB_TOKEN", "")
CORS_ORIGINS: list[str] = os.environ.get("CORS_ORIGINS", "http://localhost:3000").split(
    ","
)

# Module-level references set during lifespan
_redis: Redis | None = None
_blackboard: Blackboard | None = None
_engine: WorkflowEngine | None = None
_registry: AgentRegistry | None = None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan handler — initialize and tear down resources.

    Initializes Redis connection, Blackboard, AgentRegistry,
    RateLimiter, and WorkflowEngine. Loads all workflow definitions
    from the workflow directory.
    """
    global _redis, _blackboard, _engine, _registry

    # 1. Initialize Redis
    _redis = Redis.from_url(
        REDIS_URL,
        decode_responses=False,
    )
    logger.info("Connected to Redis at %s", REDIS_URL)

    # 2. Initialize Blackboard
    _blackboard = Blackboard(_redis)

    # 3. Initialize Agent Registry
    _registry = AgentRegistry()
    config_path = Path(AGENT_CONFIG_PATH)
    if config_path.exists():
        _registry.load_from_yaml(config_path)
        logger.info("Loaded agent config from %s", config_path)
    else:
        logger.warning(
            "Agent config not found at %s, starting with empty registry",
            config_path,
        )

    # 4. Initialize Rate Limiter with agent configs
    rate_config: dict[str, dict[str, int]] = {}
    for agent in _registry.list_all():
        rate_config[agent.name] = {
            "rpm": agent.rate_limit.rpm,
            "queue_size": agent.rate_limit.queue_size,
        }
    rate_limiter = RateLimiter(_redis, rate_config)

    # 5. Initialize Workflow Engine
    _engine = WorkflowEngine(
        redis=_redis,
        registry=_registry,
        rate_limiter=rate_limiter,
    )
    await _engine.setup()

    # 6. Load workflow definitions
    workflow_dir = Path(WORKFLOW_DIR)
    if workflow_dir.exists():
        for yaml_file in sorted(workflow_dir.glob("*.yaml")):
            try:
                _engine.load_workflow(yaml_file)
                logger.info("Loaded workflow: %s", yaml_file.name)
            except Exception as exc:
                logger.error("Failed to load workflow %s: %s", yaml_file, exc)
    else:
        logger.warning("Workflow directory not found: %s", workflow_dir)

    logger.info(
        "Controller started: %d agents, %d workflows",
        len(_registry.agent_names),
        len(_engine.loaded_workflows),
    )

    yield

    # Cleanup
    await _engine.close()
    await _registry.close()
    await _redis.aclose()
    logger.info("Controller shutdown complete")


app = FastAPI(
    title="Work Automation Platform Controller",
    description="DAG orchestrator for multi-agent AI workflows",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    """Log all incoming requests with method, path, and response status."""
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4())[:8])
    logger.info(
        "[%s] %s %s",
        request_id,
        request.method,
        request.url.path,
    )

    response = await call_next(request)

    logger.info(
        "[%s] %s %s -> %d",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
    )
    return response


@app.get("/health")
async def health() -> dict[str, Any]:
    """Controller health check endpoint.

    Returns:
        Health status with Redis connectivity and loaded workflow count.
    """
    redis_ok = False
    if _redis is not None:
        try:
            await _redis.ping()
            redis_ok = True
        except Exception:
            redis_ok = False

    status = "healthy" if redis_ok else "degraded"
    return {
        "status": status,
        "redis": "connected" if redis_ok else "disconnected",
        "workflows": len(_engine.loaded_workflows) if _engine else 0,
        "agents": len(_registry.agent_names) if _registry else 0,
    }


@app.get("/workflows")
async def list_workflows() -> dict[str, Any]:
    """List all loaded workflow definitions.

    Returns:
        Dictionary of workflow names and their configurations.
    """
    if _engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")

    workflows: dict[str, Any] = {}
    for name in _engine.loaded_workflows:
        config = _engine.get_workflow_config(name)
        workflows[name] = {
            "name": name,
            "trigger": config.get("trigger", {}) if config else {},
            "steps": len(config.get("dag", [])) if config else 0,
            "budget": config.get("budget", {}) if config else {},
            "timeout_policy": config.get("timeout_policy", {}) if config else {},
        }

    return {"workflows": workflows, "count": len(workflows)}


@app.post("/webhook/github")
async def github_webhook(request: Request) -> JSONResponse:
    """Receive and process GitHub webhook events.

    Verifies the GitHub webhook signature, parses PR events, and
    queues the corresponding workflow for execution.

    Returns:
        JSON response with task_id for tracking the workflow execution.
    """
    if not GITHUB_WEBHOOK_SECRET:
        raise HTTPException(
            status_code=500,
            detail="GitHub webhook secret not configured",
        )

    # Verify GitHub signature
    body = await verify_github_signature(request, GITHUB_WEBHOOK_SECRET)
    payload = json.loads(body)

    # Determine event type
    event_type = request.headers.get("X-GitHub-Event", "")
    logger.info("GitHub webhook received: event=%s", event_type)

    if event_type != "pull_request":
        return JSONResponse(
            content={"status": "ignored", "reason": f"Unhandled event: {event_type}"},
            status_code=200,
        )

    # Parse PR event
    try:
        pr_event = parse_pr_event(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    # Check if action is relevant
    relevant_actions = {"opened", "synchronize", "reopened"}
    if pr_event.action not in relevant_actions:
        return JSONResponse(
            content={
                "status": "ignored",
                "reason": f"Unhandled action: {pr_event.action}",
            },
            status_code=200,
        )

    if _engine is None or _blackboard is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")

    # Find matching workflow
    workflow_name = _find_workflow_for_trigger("github", event_type, pr_event.action)
    if workflow_name is None:
        return JSONResponse(
            content={"status": "ignored", "reason": "No matching workflow"},
            status_code=200,
        )

    # Queue workflow execution
    task_id = str(uuid.uuid4())
    trigger_data = {
        "source": "github",
        "event": event_type,
        "repo": pr_event.repo,
        "pr_number": pr_event.pr_number,
        "action": pr_event.action,
        "head_sha": pr_event.head_sha,
        "base_branch": pr_event.base_branch,
        "author": pr_event.author,
    }

    # Update PR status to pending
    if GITHUB_TOKEN:
        try:
            await update_pr_status(
                repo=pr_event.repo,
                sha=pr_event.head_sha,
                state="pending",
                description="Automated review in progress...",
                token=GITHUB_TOKEN,
            )
        except Exception as exc:
            logger.warning("Failed to update PR status: %s", exc)

    # Execute workflow asynchronously
    import asyncio

    asyncio.create_task(
        _execute_and_report(
            workflow_name=workflow_name,
            task_id=task_id,
            trigger_data=trigger_data,
            repo=pr_event.repo,
            pr_number=pr_event.pr_number,
            head_sha=pr_event.head_sha,
        )
    )

    return JSONResponse(
        content={
            "status": "queued",
            "task_id": task_id,
            "workflow": workflow_name,
        },
        status_code=202,
    )


@app.post("/trigger/{workflow_name}")
async def manual_trigger(
    workflow_name: str,
    request: Request,
) -> JSONResponse:
    """Manually trigger a workflow execution.

    Args:
        workflow_name: Name of the workflow to execute.

    Returns:
        JSON response with task_id for tracking.
    """
    if _engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")

    if workflow_name not in _engine.loaded_workflows:
        raise HTTPException(
            status_code=404,
            detail=f"Workflow '{workflow_name}' not found. "
            f"Available: {_engine.loaded_workflows}",
        )

    body = await request.body()
    trigger_data: dict[str, Any] = {}
    if body:
        try:
            trigger_data = json.loads(body)
        except json.JSONDecodeError:
            raise HTTPException(status_code=400, detail="Invalid JSON body")

    task_id = str(uuid.uuid4())

    import asyncio

    asyncio.create_task(
        _execute_workflow_task(
            workflow_name=workflow_name,
            task_id=task_id,
            trigger_data=trigger_data,
            repo_path=trigger_data.get("repo_path"),
        )
    )

    return JSONResponse(
        content={
            "status": "queued",
            "task_id": task_id,
            "workflow": workflow_name,
        },
        status_code=202,
    )


@app.get("/tasks/{task_id}/status")
async def task_status(task_id: str) -> dict[str, Any]:
    """Get the current status of a task from the blackboard.

    Args:
        task_id: Unique task identifier.

    Returns:
        Task status including state, results, and cost information.
    """
    if _blackboard is None or _redis is None:
        raise HTTPException(status_code=503, detail="Blackboard not initialized")

    state = await _blackboard.get_state(task_id)
    if state is None:
        raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found")

    results = await _blackboard.read(task_id)
    cost_raw = await _redis.hgetall(f"task:{task_id}:cost")
    cost: dict[str, str] = {}
    if cost_raw:
        cost = {
            k.decode() if isinstance(k, bytes) else k: (
                v.decode() if isinstance(v, bytes) else v
            )
            for k, v in cost_raw.items()
        }

    return {
        "task_id": task_id,
        "state": state,
        "results": results or {},
        "cost": cost,
    }


def _find_workflow_for_trigger(source: str, event: str, action: str) -> str | None:
    """Find a matching workflow for a given trigger.

    Scans loaded workflows to find one whose trigger configuration
    matches the incoming event source, type, and action.

    Args:
        source: Trigger source (e.g., 'github').
        event: Event type (e.g., 'pull_request').
        action: Event action (e.g., 'opened').

    Returns:
        Workflow name if found, None otherwise.
    """
    if _engine is None:
        return None

    for name in _engine.loaded_workflows:
        config = _engine.get_workflow_config(name)
        if config is None:
            continue

        trigger = config.get("trigger", {})
        if trigger.get("source") != source:
            continue

        events = trigger.get("events", [])
        # Match event patterns like "pull_request.opened"
        full_event = f"{event}.{action}"
        if full_event in events or event in events:
            return name

    return None


async def _execute_workflow_task(
    workflow_name: str,
    task_id: str,
    trigger_data: dict[str, Any],
    repo_path: str | None = None,
) -> None:
    """Execute a workflow as a background task.

    Args:
        workflow_name: Name of the workflow to execute.
        task_id: Unique task identifier.
        trigger_data: Trigger payload data.
        repo_path: Optional repository path.
    """
    if _engine is None:
        logger.error("Engine not initialized for task %s", task_id)
        return

    try:
        await _engine.execute(
            workflow_name=workflow_name,
            task_id=task_id,
            trigger_data=trigger_data,
            repo_path=repo_path,
        )
    except Exception as exc:
        logger.exception(
            "Workflow '%s' (task_id=%s) failed: %s",
            workflow_name,
            task_id,
            exc,
        )


async def _execute_and_report(
    workflow_name: str,
    task_id: str,
    trigger_data: dict[str, Any],
    repo: str,
    pr_number: int,
    head_sha: str,
) -> None:
    """Execute a workflow and post results to GitHub PR.

    Runs the workflow, formats results as markdown, posts a PR comment,
    and updates the commit status.

    Args:
        workflow_name: Workflow to execute.
        task_id: Unique task identifier.
        trigger_data: Trigger payload data.
        repo: GitHub repository (owner/repo).
        pr_number: PR number for comment posting.
        head_sha: Commit SHA for status updates.
    """
    if _engine is None:
        logger.error("Engine not initialized for task %s", task_id)
        return

    try:
        final_state = await _engine.execute(
            workflow_name=workflow_name,
            task_id=task_id,
            trigger_data=trigger_data,
            repo_path=trigger_data.get("repo_path"),
        )

        results = final_state.get("results", {})
        status = final_state.get("status", "unknown")

        # Post review comment
        if GITHUB_TOKEN and results:
            try:
                comment_body = format_review_results(results)
                await post_review_comment(
                    repo=repo,
                    pr_number=pr_number,
                    body=comment_body,
                    token=GITHUB_TOKEN,
                )
            except Exception as exc:
                logger.warning("Failed to post review comment: %s", exc)

        # Update commit status
        if GITHUB_TOKEN:
            try:
                gh_state = "success" if status == "completed" else "failure"
                description = (
                    "Review completed successfully"
                    if status == "completed"
                    else f"Review finished with status: {status}"
                )
                await update_pr_status(
                    repo=repo,
                    sha=head_sha,
                    state=gh_state,
                    description=description,
                    token=GITHUB_TOKEN,
                )
            except Exception as exc:
                logger.warning("Failed to update PR status: %s", exc)

    except Exception as exc:
        logger.exception(
            "Execute and report failed for %s (task_id=%s): %s",
            workflow_name,
            task_id,
            exc,
        )

        # Update status to error
        if GITHUB_TOKEN:
            try:
                await update_pr_status(
                    repo=repo,
                    sha=head_sha,
                    state="error",
                    description=f"Review failed: {str(exc)[:100]}",
                    token=GITHUB_TOKEN,
                )
            except Exception:
                pass
