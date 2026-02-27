"""LangGraph StateGraph-based DAG workflow orchestrator.

Loads YAML workflow definitions, constructs LangGraph StateGraphs,
and executes multi-agent pipelines with HMAC-authenticated HTTP calls,
timeout enforcement, budget tracking, health checks, and fallback routing.
"""

import asyncio
import json
import logging
import uuid
from pathlib import Path
from typing import Any, TypedDict, cast

import httpx
import yaml
from langgraph.checkpoint.redis.aio import AsyncRedisSaver
from langgraph.graph import END, START, StateGraph
from redis.asyncio import Redis

from controller.agent_registry import AgentRegistry
from controller.auth import sign_request
from controller.blackboard import Blackboard
from controller.condition_eval import eval_condition
from controller.cost_tracker import BudgetExceededError, WorkflowBudget
from controller.rate_limiter import RateLimiter
from controller.timeout_policy import TimeoutPolicy

logger = logging.getLogger(__name__)


class WorkflowState(TypedDict, total=False):
    """State schema for LangGraph workflow execution.

    Attributes:
        task_id: Unique task execution identifier.
        workflow_name: Name of the workflow definition.
        repo_path: Path to the repository being processed.
        trigger_data: Original trigger/webhook payload data.
        results: Accumulated results from each DAG step.
        error: Error information if a step fails.
        status: Current workflow status.
    """

    task_id: str
    workflow_name: str
    repo_path: str
    trigger_data: dict[str, Any]
    results: dict[str, Any]
    error: str | None
    status: str


class WorkflowEngine:
    """DAG workflow orchestrator built on LangGraph StateGraph.

    Manages the lifecycle of workflow executions: loading YAML definitions,
    compiling them into executable StateGraphs, and running them with
    full observability and safety controls.

    Args:
        redis: Async Redis client for state persistence.
        registry: Agent registry for discovery and health checking.
        rate_limiter: Per-agent rate limiter.
    """

    def __init__(
        self,
        redis: Redis,
        registry: AgentRegistry,
        rate_limiter: RateLimiter,
    ) -> None:
        self._redis = redis
        self._registry = registry
        self._rate_limiter = rate_limiter
        self._blackboard = Blackboard(redis)
        self._http_client = httpx.AsyncClient(timeout=httpx.Timeout(600.0))
        self._checkpointer: AsyncRedisSaver | None = None
        self._workflows: dict[str, dict[str, Any]] = {}
        self._compiled: dict[str, Any] = {}

    async def setup(self) -> None:
        """Initialize async resources — must be called before use.

        Sets up the AsyncRedisSaver for LangGraph checkpointing.
        """
        self._checkpointer = AsyncRedisSaver(redis_client=self._redis)
        await self._checkpointer.asetup()
        logger.info("WorkflowEngine initialized with AsyncRedisSaver")

    async def close(self) -> None:
        """Clean up resources."""
        await self._http_client.aclose()

    def load_workflow(self, yaml_path: str | Path) -> Any:
        """Load and compile a YAML workflow definition into a StateGraph.

        Parses the YAML, constructs nodes for each DAG step, wires
        up edges based on dependencies and conditions, and compiles
        the graph with the checkpointer.

        Args:
            yaml_path: Path to the workflow YAML file.

        Returns:
            Compiled LangGraph StateGraph ready for execution.

        Raises:
            FileNotFoundError: If the YAML file does not exist.
            ValueError: If the workflow definition is invalid.
        """
        path = Path(yaml_path)
        if not path.exists():
            raise FileNotFoundError(f"Workflow file not found: {path}")

        with open(path) as f:
            config = yaml.safe_load(f)

        workflow_name = config.get("name", path.stem)
        self._workflows[workflow_name] = config

        timeout_policy = TimeoutPolicy.from_yaml(config)
        budget_config = config.get("budget", {})
        dag_steps = config.get("dag", [])

        if not dag_steps:
            raise ValueError(f"Workflow '{workflow_name}' has no DAG steps")

        graph = StateGraph(WorkflowState)

        # Collect step IDs and their dependencies for edge wiring
        step_ids = {step["id"] for step in dag_steps}
        steps_with_deps: dict[str, list[str]] = {}
        steps_with_conditions: dict[str, str] = {}
        entry_steps: list[str] = []

        for step in dag_steps:
            step_id = step["id"]
            deps = step.get("depends_on", [])
            steps_with_deps[step_id] = deps

            if "condition" in step:
                steps_with_conditions[step_id] = step["condition"]

            if not deps:
                entry_steps.append(step_id)

            # Create skip node for conditional steps
            if "condition" in step:
                skip_id = f"skip_{step_id}"
                graph.add_node(skip_id, self._create_skip_node(skip_id))

            # Create the main execution node
            node_fn = self._create_node(step, timeout_policy, budget_config)
            graph.add_node(step_id, node_fn)

        # Wire edges from START to entry nodes
        for entry_id in entry_steps:
            if entry_id in steps_with_conditions:
                # Entry node with condition — not typical but supported
                graph.add_edge(START, entry_id)
            else:
                graph.add_edge(START, entry_id)

        # Wire dependency edges
        for step in dag_steps:
            step_id = step["id"]
            deps = step.get("depends_on", [])

            if not deps:
                continue

            condition = step.get("condition")

            if condition:
                # Conditional edge from the first dependency
                source = deps[0]
                router = self._make_condition_router(condition)
                skip_id = f"skip_{step_id}"

                graph.add_conditional_edges(
                    source,
                    router,
                    {True: step_id, False: skip_id},
                )

                # Additional dependencies as regular edges
                for dep in deps[1:]:
                    graph.add_edge(dep, step_id)
            else:
                for dep in deps:
                    graph.add_edge(dep, step_id)

        # Wire terminal nodes to END
        all_deps: set[str] = set()
        for deps in steps_with_deps.values():
            all_deps.update(deps)

        terminal_nodes = step_ids - all_deps
        # Include skip nodes for conditional terminals
        for step_id in list(terminal_nodes):
            if step_id in steps_with_conditions:
                skip_id = f"skip_{step_id}"
                graph.add_edge(skip_id, END)
            graph.add_edge(step_id, END)

        # Also connect skip nodes of non-terminal conditional steps
        for step_id, condition in steps_with_conditions.items():
            if step_id not in terminal_nodes:
                skip_id = f"skip_{step_id}"
                # Find what depends on this step and connect skip to those
                dependents = [
                    s["id"] for s in dag_steps if step_id in s.get("depends_on", [])
                ]
                if dependents:
                    for dep in dependents:
                        graph.add_edge(skip_id, dep)
                else:
                    graph.add_edge(skip_id, END)

        compiled = graph.compile(checkpointer=self._checkpointer)
        self._compiled[workflow_name] = compiled

        logger.info(
            "Loaded workflow '%s' with %d steps from %s",
            workflow_name,
            len(dag_steps),
            path,
        )
        return compiled

    def _create_skip_node(self, skip_id: str):
        """Create a pass-through node for skipped conditional steps.

        Args:
            skip_id: Identifier for the skip node.

        Returns:
            Async function that passes state through unchanged.
        """

        async def skip_node(state: WorkflowState) -> WorkflowState:
            logger.info("Skipping step: %s", skip_id)
            results = dict(state.get("results", {}))
            results[skip_id] = {"skipped": True}
            return cast(WorkflowState, {**state, "results": results})

        return skip_node

    def _create_node(
        self,
        step_config: dict[str, Any],
        timeout_policy: TimeoutPolicy,
        budget_config: dict[str, Any],
    ):
        """Create an async execution node for a DAG step.

        Each node performs: health check -> fallback routing -> rate limiting ->
        budget verification -> HMAC-signed HTTP call -> result recording.

        Args:
            step_config: Step configuration from YAML DAG.
            timeout_policy: Timeout policy for this workflow.
            budget_config: Budget configuration for this workflow.

        Returns:
            Async function suitable for use as a LangGraph node.
        """
        step_id = step_config["id"]
        agent_name = step_config.get("agent", step_id)
        step_timeout = timeout_policy.step_timeout(step_config)

        async def node(state: WorkflowState) -> WorkflowState:
            task_id = state.get("task_id", "unknown")
            results = dict(state.get("results", {}))
            logger.info(
                "Executing step '%s' for task %s (agent: %s, timeout: %ds)",
                step_id,
                task_id,
                agent_name,
                step_timeout,
            )

            try:
                # 1. Health check + fallback routing
                agent_config = self._registry.get(agent_name)
                is_healthy = await self._registry.is_healthy(agent_name)

                if not is_healthy:
                    fallback = self._registry.get_fallback(agent_name)
                    if fallback is not None:
                        logger.warning(
                            "Agent '%s' unhealthy, falling back to '%s'",
                            agent_name,
                            fallback.name,
                        )
                        agent_config = fallback
                    else:
                        logger.error(
                            "Agent '%s' unhealthy with no fallback", agent_name
                        )
                        results[step_id] = {
                            "error": f"Agent '{agent_name}' is unavailable",
                            "step": step_id,
                        }
                        return cast(WorkflowState, {**state, "results": results, "status": "degraded"})

                # 2. Rate limiting
                await self._rate_limiter.acquire(agent_config.name)

                # 3. Budget check
                if budget_config.get("max_usd"):
                    budget = WorkflowBudget(
                        workflow_id=state.get("workflow_name", "unknown"),
                        task_id=task_id,
                        max_usd=budget_config["max_usd"],
                    )
                    await budget.check_budget(agent_config.model)

                # 4. Build request payload
                request_body = json.dumps(
                    {
                        "task_id": task_id,
                        "agent_role": step_id,
                        "agent_id": agent_config.name,
                        "repo_path": state.get("repo_path"),
                        "timeout": step_timeout,
                        "params": step_config.get("params", {}),
                        "context": {
                            k: v
                            for k, v in results.items()
                            if not k.startswith("skip_")
                        },
                    }
                ).encode()

                # 5. Sign and send request
                headers = sign_request("POST", "/task", request_body)
                headers["Content-Type"] = "application/json"

                response = await asyncio.wait_for(
                    self._http_client.post(
                        f"{agent_config.server}/task",
                        content=request_body,
                        headers=headers,
                    ),
                    timeout=step_timeout + 30,  # 30s network margin
                )

                result = response.json()

                # 6. Record result
                if result.get("status") == "timeout":
                    results[step_id] = {
                        "error": "timeout",
                        "step": step_id,
                    }
                    logger.warning("Step '%s' timed out for task %s", step_id, task_id)
                elif result.get("status") == "error":
                    results[step_id] = {
                        "error": result.get("error", "unknown"),
                        "step": step_id,
                    }
                    logger.error(
                        "Step '%s' failed for task %s: %s",
                        step_id,
                        task_id,
                        result.get("error"),
                    )
                else:
                    results[step_id] = result.get("result", {})
                    logger.info("Step '%s' completed for task %s", step_id, task_id)

                # 7. Record to blackboard
                await self._blackboard.write(
                    task_id=task_id,
                    key=step_id,
                    value=results[step_id],
                    agent_id=agent_config.name,
                )

                # 8. Record token usage if available
                usage = result.get("result", {}).get("usage")
                if usage and budget_config.get("max_usd"):
                    budget = WorkflowBudget(
                        workflow_id=state.get("workflow_name", "unknown"),
                        task_id=task_id,
                        max_usd=budget_config["max_usd"],
                    )
                    await budget.record(
                        input_tokens=usage.get("input_tokens", 0),
                        output_tokens=usage.get("output_tokens", 0),
                        cache_read_tokens=usage.get("cache_read_tokens", 0),
                    )
                    await budget.persist(self._redis, agent_config.model)

            except BudgetExceededError as exc:
                logger.error("Budget exceeded at step '%s': %s", step_id, exc)
                results[step_id] = {"error": str(exc), "step": step_id}
                return cast(WorkflowState, {
                    **state,
                    "results": results,
                    "error": str(exc),
                    "status": "budget_exceeded",
                })

            except asyncio.TimeoutError:
                logger.error(
                    "Step '%s' timed out after %ds for task %s",
                    step_id,
                    step_timeout,
                    task_id,
                )
                results[step_id] = {"error": "timeout", "step": step_id}

            except httpx.HTTPError as exc:
                logger.error(
                    "HTTP error at step '%s' for task %s: %s",
                    step_id,
                    task_id,
                    exc,
                )
                results[step_id] = {
                    "error": f"HTTP error: {exc}",
                    "step": step_id,
                }

            except Exception as exc:
                logger.exception(
                    "Unexpected error at step '%s' for task %s",
                    step_id,
                    task_id,
                )
                results[step_id] = {
                    "error": f"Unexpected: {exc}",
                    "step": step_id,
                }

            return cast(WorkflowState, {**state, "results": results})

        return node

    def _make_condition_router(self, condition_expr: str):
        """Convert a condition expression string to a LangGraph routing function.

        Uses simpleeval for safe expression evaluation.

        Args:
            condition_expr: Condition string from YAML (e.g., "review.severity >= 'high'").

        Returns:
            Function that takes workflow state and returns True/False for routing.
        """

        def router(state: WorkflowState) -> bool:
            context = state.get("results", {})
            try:
                result = eval_condition(condition_expr, context)
                logger.debug("Condition '%s' evaluated to %s", condition_expr, result)
                return result
            except ValueError as exc:
                logger.warning(
                    "Condition evaluation failed for '%s': %s — defaulting to False",
                    condition_expr,
                    exc,
                )
                return False

        return router

    async def execute(
        self,
        workflow_name: str,
        task_id: str | None = None,
        trigger_data: dict[str, Any] | None = None,
        repo_path: str | None = None,
    ) -> WorkflowState:
        """Execute a loaded workflow.

        Args:
            workflow_name: Name of the workflow to execute.
            task_id: Unique task ID (auto-generated if not provided).
            trigger_data: Data from the trigger (webhook payload, etc.).
            repo_path: Path to the repository being processed.

        Returns:
            Final workflow state after execution.

        Raises:
            KeyError: If the workflow has not been loaded.
        """
        if workflow_name not in self._compiled:
            raise KeyError(
                f"Workflow '{workflow_name}' not loaded. "
                f"Available: {list(self._compiled.keys())}"
            )

        task_id = task_id or str(uuid.uuid4())
        compiled = self._compiled[workflow_name]
        config = self._workflows[workflow_name]
        timeout_policy = TimeoutPolicy.from_yaml(config)

        # Initialize state
        initial_state = WorkflowState(
            task_id=task_id,
            workflow_name=workflow_name,
            repo_path=repo_path or "",
            trigger_data=trigger_data or {},
            results={},
            error=None,
            status="running",
        )

        # Store input in blackboard
        await self._blackboard.set_input(task_id, trigger_data or {})
        await self._blackboard.set_state(task_id, "running")

        logger.info(
            "Starting workflow '%s' (task_id=%s, timeout=%ds)",
            workflow_name,
            task_id,
            timeout_policy.total_workflow_timeout,
        )

        try:
            # Execute with global workflow timeout
            final_state = await asyncio.wait_for(
                compiled.ainvoke(
                    initial_state,
                    config={"configurable": {"thread_id": task_id}},
                ),
                timeout=timeout_policy.total_workflow_timeout,
            )

            status = final_state.get("status", "completed")
            if final_state.get("error"):
                status = "failed"
            else:
                status = "completed"

            await self._blackboard.set_state(task_id, status)
            logger.info(
                "Workflow '%s' (task_id=%s) completed with status: %s",
                workflow_name,
                task_id,
                status,
            )
            return final_state

        except asyncio.TimeoutError:
            logger.error(
                "Workflow '%s' (task_id=%s) timed out after %ds",
                workflow_name,
                task_id,
                timeout_policy.total_workflow_timeout,
            )
            await self._blackboard.set_state(task_id, "timeout")
            return cast(WorkflowState, {
                **initial_state,
                "error": f"Workflow timed out after {timeout_policy.total_workflow_timeout}s",
                "status": "timeout",
            })

        except Exception as exc:
            logger.exception(
                "Workflow '%s' (task_id=%s) failed unexpectedly",
                workflow_name,
                task_id,
            )
            await self._blackboard.set_state(task_id, "failed")
            return cast(WorkflowState, {**initial_state, "error": str(exc), "status": "failed"})

    @property
    def loaded_workflows(self) -> list[str]:
        """Return names of all loaded workflows."""
        return list(self._compiled.keys())

    def get_workflow_config(self, workflow_name: str) -> dict[str, Any] | None:
        """Get the raw YAML config for a loaded workflow.

        Args:
            workflow_name: Workflow identifier.

        Returns:
            Parsed YAML config dict, or None if not loaded.
        """
        return self._workflows.get(workflow_name)
