"""Token bucket rate limiter per agent backed by Redis.

Implements a distributed token bucket algorithm using Redis for
shared state. Each agent has its own bucket with configurable
requests-per-minute (rpm) and queue size limits.
"""

import asyncio
import logging
import time

from redis.asyncio import Redis

logger = logging.getLogger(__name__)

# Default configuration
_DEFAULT_RPM: int = 10
_DEFAULT_QUEUE_SIZE: int = 50
_POLL_INTERVAL: float = 0.1  # seconds between token availability checks


class RateLimitExceededError(Exception):
    """Raised when the rate limit queue is full and cannot accept new requests."""

    pass


class RateLimiter:
    """Distributed token bucket rate limiter backed by Redis.

    Each agent gets an independent token bucket. Tokens replenish at
    a rate of `rpm / 60` tokens per second. Callers block (async sleep)
    until a token is available or the queue overflows.

    Args:
        redis: Async Redis client instance.
        config: Dict of agent_name -> {rpm: int, queue_size: int}.
    """

    def __init__(
        self,
        redis: Redis,
        config: dict[str, dict[str, int]] | None = None,
    ) -> None:
        self._redis = redis
        self._config = config or {}
        self._locks: dict[str, asyncio.Lock] = {}

    def _get_lock(self, agent_name: str) -> asyncio.Lock:
        """Get or create a per-agent asyncio lock for local coordination."""
        if agent_name not in self._locks:
            self._locks[agent_name] = asyncio.Lock()
        return self._locks[agent_name]

    def _get_agent_config(self, agent_name: str) -> tuple[int, int]:
        """Get rpm and queue_size for an agent.

        Args:
            agent_name: Agent identifier.

        Returns:
            Tuple of (rpm, queue_size).
        """
        cfg = self._config.get(agent_name, {})
        rpm = cfg.get("rpm", _DEFAULT_RPM)
        queue_size = cfg.get("queue_size", _DEFAULT_QUEUE_SIZE)
        return rpm, queue_size

    def configure_agent(self, agent_name: str, rpm: int, queue_size: int) -> None:
        """Configure rate limits for a specific agent.

        Args:
            agent_name: Agent identifier.
            rpm: Maximum requests per minute.
            queue_size: Maximum number of requests that can queue.
        """
        self._config[agent_name] = {"rpm": rpm, "queue_size": queue_size}
        logger.info(
            "Rate limiter configured: agent=%s, rpm=%d, queue_size=%d",
            agent_name,
            rpm,
            queue_size,
        )

    async def acquire(self, agent_name: str) -> None:
        """Acquire a rate limit token for the specified agent.

        Blocks asynchronously until a token is available. Uses Redis
        sorted sets to track request timestamps within the current window.

        Args:
            agent_name: Agent identifier to acquire token for.

        Raises:
            RateLimitExceededError: If the wait queue exceeds queue_size.
        """
        rpm, queue_size = self._get_agent_config(agent_name)
        bucket_key = f"ratelimit:{agent_name}:bucket"
        queue_key = f"ratelimit:{agent_name}:queue"
        window_seconds = 60.0
        poll_count = 0
        max_polls = int(queue_size * window_seconds / rpm / _POLL_INTERVAL)

        async with self._get_lock(agent_name):
            while True:
                now = time.time()
                window_start = now - window_seconds

                # Clean expired entries outside the current window
                await self._redis.zremrangebyscore(bucket_key, "-inf", window_start)

                # Count requests in current window
                current_count = await self._redis.zcard(bucket_key)

                if current_count < rpm:
                    # Token available — record this request
                    await self._redis.zadd(bucket_key, {str(now): now})
                    # Set TTL on the bucket key to auto-cleanup
                    await self._redis.expire(bucket_key, int(window_seconds) + 10)
                    # Remove from wait queue if present
                    await self._redis.decr(queue_key)
                    logger.debug(
                        "Rate limit acquired: agent=%s, usage=%d/%d",
                        agent_name,
                        current_count + 1,
                        rpm,
                    )
                    return

                # No token available — check queue capacity
                queue_depth = int(await self._redis.get(queue_key) or 0)
                if queue_depth >= queue_size:
                    raise RateLimitExceededError(
                        f"Rate limit queue full for agent '{agent_name}': "
                        f"{queue_depth}/{queue_size} queued, {current_count}/{rpm} rpm"
                    )

                if poll_count == 0:
                    # First wait — register in queue
                    await self._redis.incr(queue_key)
                    await self._redis.expire(queue_key, int(window_seconds) + 10)

                poll_count += 1
                if poll_count > max_polls:
                    await self._redis.decr(queue_key)
                    raise RateLimitExceededError(
                        f"Rate limit timeout for agent '{agent_name}' "
                        f"after {poll_count} polls"
                    )

                # Calculate optimal sleep based on next token availability
                oldest_entries = await self._redis.zrange(
                    bucket_key, 0, 0, withscores=True
                )
                if oldest_entries:
                    oldest_ts = oldest_entries[0][1]
                    wait_time = max(_POLL_INTERVAL, (oldest_ts + window_seconds) - now)
                else:
                    wait_time = _POLL_INTERVAL

                logger.debug(
                    "Rate limit waiting: agent=%s, usage=%d/%d, wait=%.2fs",
                    agent_name,
                    current_count,
                    rpm,
                    wait_time,
                )
                await asyncio.sleep(min(wait_time, 5.0))

    async def get_usage(self, agent_name: str) -> dict[str, int]:
        """Get current rate limit usage for an agent.

        Args:
            agent_name: Agent identifier.

        Returns:
            Dictionary with current usage, rpm limit, and queue depth.
        """
        rpm, queue_size = self._get_agent_config(agent_name)
        bucket_key = f"ratelimit:{agent_name}:bucket"
        queue_key = f"ratelimit:{agent_name}:queue"

        now = time.time()
        window_start = now - 60.0
        await self._redis.zremrangebyscore(bucket_key, "-inf", window_start)

        current = await self._redis.zcard(bucket_key)
        queued = int(await self._redis.get(queue_key) or 0)

        return {
            "current_rpm": current,
            "max_rpm": rpm,
            "queue_depth": max(0, queued),
            "queue_size": queue_size,
        }

    async def reset(self, agent_name: str) -> None:
        """Reset rate limit counters for an agent.

        Args:
            agent_name: Agent identifier to reset.
        """
        bucket_key = f"ratelimit:{agent_name}:bucket"
        queue_key = f"ratelimit:{agent_name}:queue"
        await self._redis.delete(bucket_key, queue_key)
        logger.info("Rate limit reset for agent '%s'", agent_name)
