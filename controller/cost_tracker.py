"""Workflow-level token budget tracking and cost management.

Tracks token consumption across multi-agent workflows and enforces
per-workflow budget limits to prevent runaway costs. Thread-safe
via asyncio.Lock for concurrent agent operations.
"""

import asyncio
import logging
from dataclasses import dataclass, field

from redis.asyncio import Redis

logger = logging.getLogger(__name__)

# Model pricing in USD per 1M tokens (2025 rates)
MODEL_PRICING: dict[str, dict[str, float]] = {
    "claude-opus-4": {"input": 15.00, "output": 75.00, "cache_read": 1.50},
    "claude-sonnet-4-5": {"input": 3.00, "output": 15.00, "cache_read": 0.30},
    "claude-sonnet-4": {"input": 3.00, "output": 15.00, "cache_read": 0.30},
    "claude-haiku-3-5": {"input": 0.80, "output": 4.00, "cache_read": 0.08},
    "codex": {"input": 0.00, "output": 0.00, "cache_read": 0.00},  # Pro subscription
}


class BudgetExceededError(Exception):
    """Raised when a workflow exceeds its configured budget limit."""

    pass


@dataclass
class WorkflowBudget:
    """Per-workflow cost tracking with budget enforcement.

    Attributes:
        workflow_id: Identifier for the workflow definition.
        task_id: Unique identifier for this workflow execution instance.
        max_usd: Maximum allowed cost in USD for this workflow run.
    """

    workflow_id: str
    task_id: str
    max_usd: float
    _input_tokens: int = field(default=0, init=False, repr=False)
    _output_tokens: int = field(default=0, init=False, repr=False)
    _cache_read_tokens: int = field(default=0, init=False, repr=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False)

    def cost_usd(self, model: str) -> float:
        """Calculate cumulative cost in USD for the given model.

        Args:
            model: Model identifier key from MODEL_PRICING.

        Returns:
            Total cost in USD based on accumulated token counts.
        """
        pricing = MODEL_PRICING.get(model, MODEL_PRICING["claude-sonnet-4-5"])
        return (
            self._input_tokens * pricing["input"]
            + self._output_tokens * pricing["output"]
            + self._cache_read_tokens * pricing["cache_read"]
        ) / 1_000_000

    async def check_budget(self, model: str) -> None:
        """Verify budget has not been exceeded before an LLM call.

        Args:
            model: Model identifier to compute cost against.

        Raises:
            BudgetExceededError: If current cost meets or exceeds max_usd.
        """
        current = self.cost_usd(model)
        if current >= self.max_usd:
            msg = (
                f"Workflow {self.workflow_id} exceeded ${self.max_usd:.4f} "
                f"(current: ${current:.4f})"
            )
            logger.error(msg)
            raise BudgetExceededError(msg)

    async def record(
        self,
        input_tokens: int,
        output_tokens: int,
        cache_read_tokens: int = 0,
    ) -> None:
        """Record token usage from an LLM call. Thread-safe via asyncio.Lock.

        Args:
            input_tokens: Number of input tokens consumed.
            output_tokens: Number of output tokens generated.
            cache_read_tokens: Number of tokens served from cache.
        """
        async with self._lock:
            self._input_tokens += input_tokens
            self._output_tokens += output_tokens
            self._cache_read_tokens += cache_read_tokens
        logger.debug(
            "Recorded tokens for %s: in=%d, out=%d, cache=%d",
            self.task_id,
            input_tokens,
            output_tokens,
            cache_read_tokens,
        )

    async def persist(self, redis: Redis, model: str) -> None:
        """Persist cost metrics to Redis blackboard for observability.

        Args:
            redis: Async Redis client instance.
            model: Model identifier for cost calculation.
        """
        cost_key = f"task:{self.task_id}:cost"
        await redis.hset(
            cost_key,
            mapping={
                "workflow_id": self.workflow_id,
                "input_tokens": str(self._input_tokens),
                "output_tokens": str(self._output_tokens),
                "cache_read_tokens": str(self._cache_read_tokens),
                "cost_usd": f"{self.cost_usd(model):.6f}",
                "max_usd": f"{self.max_usd:.4f}",
            },
        )
        logger.info(
            "Persisted cost for task %s: $%s / $%s",
            self.task_id,
            f"{self.cost_usd(model):.6f}",
            f"{self.max_usd:.4f}",
        )

    @property
    def input_tokens(self) -> int:
        """Total input tokens consumed."""
        return self._input_tokens

    @property
    def output_tokens(self) -> int:
        """Total output tokens generated."""
        return self._output_tokens

    @property
    def cache_read_tokens(self) -> int:
        """Total tokens served from cache."""
        return self._cache_read_tokens
