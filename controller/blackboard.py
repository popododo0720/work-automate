"""Redis-backed shared state (Blackboard) with optimistic locking.

Provides a shared workspace where all agents can read/write results.
Concurrency is managed via Redis WATCH/MULTI/EXEC optimistic locking
with exponential backoff retry on contention.

Key structure:
    task:{id}:results  — Hash of agent results (per-key versioning)
    task:{id}:input    — Original request data
    task:{id}:state    — Workflow progress state
    task:{id}:events   — Pub/Sub channel for state change notifications
"""

import asyncio
import json
import logging
from datetime import datetime, timezone

from redis.asyncio import Redis
from redis.exceptions import WatchError

logger = logging.getLogger(__name__)


class Blackboard:
    """Redis-backed shared state for multi-agent coordination.

    Each agent writes to its own key within a task's result hash,
    minimizing contention. When concurrent writes to the same key
    occur, optimistic locking ensures atomicity.

    Args:
        redis: Async Redis client instance (redis.asyncio.Redis).
    """

    def __init__(self, redis: Redis) -> None:
        self.redis = redis

    async def write(
        self,
        task_id: str,
        key: str,
        value: dict,
        agent_id: str,
        max_retries: int = 10,
    ) -> dict:
        """Write agent result to the blackboard with optimistic locking.

        Uses Redis WATCH/MULTI/EXEC to ensure atomic updates. On contention
        (WatchError), retries with exponential backoff.

        Args:
            task_id: Unique task identifier.
            key: Result key (typically the agent role, e.g., 'code_analyzer').
            value: Result data dictionary to store.
            agent_id: Identifier of the writing agent.
            max_retries: Maximum retry attempts on write contention.

        Returns:
            The stored entry dict including metadata (version, timestamp, agent).

        Raises:
            RuntimeError: If write fails after all retry attempts.
        """
        result_key = f"task:{task_id}:results"

        for attempt in range(max_retries):
            try:
                async with self.redis.pipeline(transaction=False) as pipe:
                    # Phase 1: WATCH — detect external modifications
                    await pipe.watch(result_key)

                    # Phase 2: Read current value (immediate execution mode)
                    raw = await pipe.hget(result_key, key)
                    current = json.loads(raw) if raw else {}
                    current_version = current.get("version", 0)

                    entry = {
                        "data": value,
                        "agent": agent_id,
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "version": current_version + 1,
                    }

                    # Phase 3: Begin transaction (buffered mode)
                    pipe.multi()
                    pipe.hset(result_key, key, json.dumps(entry))

                    # Phase 4: EXEC — raises WatchError if key changed externally
                    await pipe.execute()

                # Publish state change event outside transaction
                await self.redis.publish(
                    f"task:{task_id}:events",
                    json.dumps({"type": "state_change", "key": key, "agent": agent_id}),
                )

                logger.info(
                    "Blackboard write: task=%s, key=%s, agent=%s, version=%d",
                    task_id,
                    key,
                    agent_id,
                    entry["version"],
                )
                return entry

            except WatchError:
                backoff = 0.01 * (2 ** min(attempt, 6))
                logger.warning(
                    "Write contention on task=%s key=%s (attempt %d/%d), "
                    "retrying in %.3fs",
                    task_id,
                    key,
                    attempt + 1,
                    max_retries,
                    backoff,
                )
                await asyncio.sleep(backoff)
                continue

        raise RuntimeError(
            f"Blackboard write failed after {max_retries} retries: "
            f"task={task_id}, key={key}, agent={agent_id}"
        )

    async def read(self, task_id: str, key: str | None = None) -> dict[str, object] | None:
        """Read results from the blackboard.

        Args:
            task_id: Unique task identifier.
            key: Optional specific key to read. If None, returns all results.

        Returns:
            Single entry dict if key specified, or dict of all entries.
            None if the specified key does not exist.
        """
        if key:
            raw = await self.redis.hget(f"task:{task_id}:results", key)
            if raw is None:
                return None
            return json.loads(raw)

        raw_all = await self.redis.hgetall(f"task:{task_id}:results")
        return {k: json.loads(v) for k, v in raw_all.items()}

    async def read_context(self, task_id: str) -> dict[str, object]:
        """Aggregate all previous agent results as context for the next agent.

        Combines results, original input, and workflow state into a single
        context dictionary that agents use for informed decision-making.

        Args:
            task_id: Unique task identifier.

        Returns:
            Aggregated context dictionary with previous_findings, task_input,
            and workflow_state.
        """
        all_results = await self.read(task_id)
        task_input_raw = await self.redis.get(f"task:{task_id}:input")
        workflow_state_raw = await self.redis.get(f"task:{task_id}:state")

        task_input = None
        if task_input_raw:
            try:
                task_input = json.loads(task_input_raw)
            except (json.JSONDecodeError, TypeError):
                task_input = task_input_raw

        workflow_state = None
        if workflow_state_raw:
            try:
                workflow_state = json.loads(workflow_state_raw)
            except (json.JSONDecodeError, TypeError):
                workflow_state = workflow_state_raw

        return {
            "previous_findings": all_results or {},
            "task_input": task_input,
            "workflow_state": workflow_state,
        }

    async def set_input(self, task_id: str, input_data: dict) -> None:
        """Store the original task input data.

        Args:
            task_id: Unique task identifier.
            input_data: Original request/trigger data.
        """
        await self.redis.set(
            f"task:{task_id}:input",
            json.dumps(input_data),
        )

    async def set_state(self, task_id: str, state: str) -> None:
        """Update the workflow progress state.

        Args:
            task_id: Unique task identifier.
            state: State string (e.g., 'pending', 'running', 'completed', 'failed').
        """
        await self.redis.set(f"task:{task_id}:state", json.dumps(state))
        await self.redis.publish(
            f"task:{task_id}:events",
            json.dumps({"type": "state_change", "key": "_state", "state": state}),
        )

    async def get_state(self, task_id: str) -> str | None:
        """Get the current workflow state.

        Args:
            task_id: Unique task identifier.

        Returns:
            Current state string, or None if not set.
        """
        raw = await self.redis.get(f"task:{task_id}:state")
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            return raw
