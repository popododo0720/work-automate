"""Health check and load monitoring for the Agent Server.

Provides system resource metrics (CPU, memory) via psutil and tracks
active task count using an asyncio-safe counter. Used by the /health
endpoint to report server availability and load to the Controller.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Literal

import psutil
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class HealthStatus(BaseModel):
    """Pydantic v2 model representing the health status of an agent server."""

    status: Literal["available", "busy", "overloaded", "unhealthy"] = Field(
        description="Current server availability status."
    )
    cpu_percent: float = Field(
        ge=0.0,
        le=100.0,
        description="Current CPU utilization percentage (0-100).",
    )
    memory_percent: float = Field(
        ge=0.0,
        le=100.0,
        description="Current memory utilization percentage (0-100).",
    )
    active_tasks: int = Field(
        ge=0,
        description="Number of agent tasks currently executing.",
    )
    max_tasks: int = Field(
        default=4,
        ge=1,
        description="Maximum concurrent tasks this server will accept.",
    )


class ActiveTaskCounter:
    """Thread-safe (asyncio-safe) counter for tracking in-flight agent tasks.

    Uses an asyncio.Lock to guarantee atomic increment/decrement even when
    multiple coroutines modify the counter concurrently.
    """

    def __init__(self, max_tasks: int = 4) -> None:
        self._count: int = 0
        self._max_tasks: int = max_tasks
        self._lock: asyncio.Lock = asyncio.Lock()

    @property
    def count(self) -> int:
        """Return the current number of active tasks."""
        return self._count

    @property
    def max_tasks(self) -> int:
        """Return the configured maximum concurrent tasks."""
        return self._max_tasks

    async def increment(self) -> int:
        """Atomically increment the active task count.

        Returns:
            The new count after incrementing.
        """
        async with self._lock:
            self._count += 1
            logger.debug("Active tasks incremented to %d", self._count)
            return self._count

    async def decrement(self) -> int:
        """Atomically decrement the active task count.

        Clamps to zero to prevent negative counts in edge cases
        (e.g. double-decrement from exception handling).

        Returns:
            The new count after decrementing.
        """
        async with self._lock:
            self._count = max(0, self._count - 1)
            logger.debug("Active tasks decremented to %d", self._count)
            return self._count

    def is_at_capacity(self) -> bool:
        """Check whether the server has reached its task capacity."""
        return self._count >= self._max_tasks


def get_current_load(task_counter: ActiveTaskCounter | None = None) -> dict[str, Any]:
    """Collect current system load metrics.

    Gathers CPU and memory utilization via psutil, plus active task count
    from the provided counter. This is a synchronous call because psutil
    operations are fast (< 1ms) and do not benefit from async.

    Args:
        task_counter: Optional counter tracking in-flight tasks.
            If None, active_tasks and max_tasks default to 0 and 4.

    Returns:
        A dict with keys: cpu_percent, memory_percent, active_tasks, max_tasks.
    """
    try:
        cpu_percent = psutil.cpu_percent(interval=None)
        memory_info = psutil.virtual_memory()
        memory_percent = memory_info.percent
    except Exception:
        logger.exception("Failed to collect system metrics via psutil")
        cpu_percent = -1.0
        memory_percent = -1.0

    active_tasks = task_counter.count if task_counter else 0
    max_tasks = task_counter.max_tasks if task_counter else 4

    return {
        "cpu_percent": cpu_percent,
        "memory_percent": memory_percent,
        "active_tasks": active_tasks,
        "max_tasks": max_tasks,
    }


def determine_status(
    cpu_percent: float,
    memory_percent: float,
    active_tasks: int,
    max_tasks: int,
) -> Literal["available", "busy", "overloaded", "unhealthy"]:
    """Determine the health status based on current resource utilization.

    Thresholds:
        - unhealthy: CPU or memory metrics unavailable (negative values)
        - overloaded: CPU >= 95% or memory >= 95% or tasks >= max_tasks
        - busy: CPU >= 80% or memory >= 80% or tasks >= max_tasks * 0.75
        - available: everything else

    Args:
        cpu_percent: Current CPU utilization (0-100, or -1 on error).
        memory_percent: Current memory utilization (0-100, or -1 on error).
        active_tasks: Number of currently executing tasks.
        max_tasks: Maximum concurrent tasks allowed.

    Returns:
        One of "available", "busy", "overloaded", or "unhealthy".
    """
    if cpu_percent < 0 or memory_percent < 0:
        return "unhealthy"

    if cpu_percent >= 95.0 or memory_percent >= 95.0 or active_tasks >= max_tasks:
        return "overloaded"

    busy_task_threshold = int(max_tasks * 0.75)
    if (
        cpu_percent >= 80.0
        or memory_percent >= 80.0
        or active_tasks >= busy_task_threshold
    ):
        return "busy"

    return "available"


def build_health_status(task_counter: ActiveTaskCounter | None = None) -> HealthStatus:
    """Build a complete HealthStatus model from current system state.

    Combines system metrics from psutil with active task tracking to produce
    a single health status response suitable for the /health endpoint.

    Args:
        task_counter: Optional counter tracking in-flight tasks.

    Returns:
        A fully populated HealthStatus instance.
    """
    load = get_current_load(task_counter)
    status = determine_status(
        cpu_percent=load["cpu_percent"],
        memory_percent=load["memory_percent"],
        active_tasks=load["active_tasks"],
        max_tasks=load["max_tasks"],
    )
    return HealthStatus(
        status=status,
        cpu_percent=max(0.0, load["cpu_percent"]),
        memory_percent=max(0.0, load["memory_percent"]),
        active_tasks=load["active_tasks"],
        max_tasks=load["max_tasks"],
    )
