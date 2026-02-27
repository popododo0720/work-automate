"""Agent discovery, health checking, and fallback routing.

Manages the registry of available AI agents, their capabilities,
health status, and fallback chains. Agents are defined in YAML
configuration and discovered at startup.
"""

import logging
import time
from pathlib import Path
from typing import Any

import httpx
import yaml
from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger(__name__)

# Health check result cache TTL in seconds
_HEALTH_CACHE_TTL: float = 30.0


class RateLimitConfig(BaseModel):
    """Rate limit configuration for an agent."""

    model_config = ConfigDict(frozen=True)

    rpm: int = 10
    queue_size: int = 50


class AgentConfig(BaseModel):
    """Configuration for a registered agent.

    Attributes:
        name: Unique agent identifier.
        server: Base URL of the agent server (e.g., 'http://server-a:8080').
        backend: Runtime backend ('claude_code' or 'codex').
        model: LLM model identifier.
        capabilities: List of capability tags for routing.
        tools: List of MCP tool identifiers available to the agent.
        rate_limit: Rate limiting configuration.
        timeout: Default timeout in seconds for this agent.
        fallback: Name of fallback agent, or None.
    """

    model_config = ConfigDict(frozen=True)

    name: str
    server: str
    backend: str = "claude_code"
    model: str = "claude-sonnet-4-5"
    capabilities: list[str] = Field(default_factory=list)
    tools: list[str] = Field(default_factory=list)
    rate_limit: RateLimitConfig = Field(default_factory=RateLimitConfig)
    timeout: int = 300
    fallback: str | None = None


class AgentRegistry:
    """Agent discovery, health checking, and fallback routing.

    Loads agent configurations from YAML, provides capability-based
    lookup, caches health check results, and routes to fallback
    agents when primaries are unhealthy.
    """

    def __init__(self) -> None:
        self._agents: dict[str, AgentConfig] = {}
        self._health_cache: dict[str, tuple[bool, float]] = {}
        self._http_client: httpx.AsyncClient = httpx.AsyncClient(
            timeout=httpx.Timeout(10.0)
        )

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        await self._http_client.aclose()

    def load_from_yaml(self, path: str | Path) -> None:
        """Load agent configurations from a YAML file.

        Expected YAML structure:
            agents:
              code_analyzer:
                server: "http://server-a:8080"
                backend: "claude_code"
                ...

        Args:
            path: Path to the agents.yaml configuration file.

        Raises:
            FileNotFoundError: If the YAML file does not exist.
            ValueError: If the YAML structure is invalid.
        """
        config_path = Path(path)
        if not config_path.exists():
            raise FileNotFoundError(f"Agent config not found: {config_path}")

        with open(config_path) as f:
            raw = yaml.safe_load(f)

        if not raw or "agents" not in raw:
            raise ValueError(f"Invalid agent config structure in {config_path}")

        agents_data: dict[str, dict[str, Any]] = raw["agents"]
        for agent_name, agent_data in agents_data.items():
            # Convert nested rate_limit dict to RateLimitConfig
            if "rate_limit" in agent_data and isinstance(
                agent_data["rate_limit"], dict
            ):
                agent_data["rate_limit"] = RateLimitConfig(**agent_data["rate_limit"])

            self._agents[agent_name] = AgentConfig(name=agent_name, **agent_data)
            logger.info(
                "Registered agent: %s -> %s (%s)",
                agent_name,
                agent_data.get("server"),
                agent_data.get("model"),
            )

        logger.info("Loaded %d agents from %s", len(self._agents), config_path)

    def load_from_dict(self, agents: dict[str, dict[str, Any]]) -> None:
        """Load agent configurations from a dictionary (for programmatic use).

        Args:
            agents: Dictionary of agent name -> configuration mappings.
        """
        for agent_name, agent_data in agents.items():
            if "rate_limit" in agent_data and isinstance(
                agent_data["rate_limit"], dict
            ):
                agent_data["rate_limit"] = RateLimitConfig(**agent_data["rate_limit"])
            self._agents[agent_name] = AgentConfig(name=agent_name, **agent_data)

    def get(self, agent_name: str) -> AgentConfig:
        """Retrieve an agent's configuration by name.

        Args:
            agent_name: Registered agent identifier.

        Returns:
            AgentConfig for the requested agent.

        Raises:
            KeyError: If the agent is not registered.
        """
        if agent_name not in self._agents:
            raise KeyError(
                f"Agent '{agent_name}' not found. "
                f"Available: {list(self._agents.keys())}"
            )
        return self._agents[agent_name]

    def get_fallback(self, agent_name: str) -> AgentConfig | None:
        """Get the fallback agent for a given agent.

        Args:
            agent_name: Primary agent identifier.

        Returns:
            AgentConfig of the fallback agent, or None if no fallback configured.

        Raises:
            KeyError: If the primary agent is not registered, or if
                      the configured fallback agent is not registered.
        """
        primary = self.get(agent_name)
        if primary.fallback is None:
            logger.warning("No fallback configured for agent '%s'", agent_name)
            return None
        try:
            fallback = self.get(primary.fallback)
            logger.info("Falling back from '%s' to '%s'", agent_name, primary.fallback)
            return fallback
        except KeyError:
            logger.error(
                "Fallback agent '%s' for '%s' not found in registry",
                primary.fallback,
                agent_name,
            )
            return None

    async def is_healthy(self, agent_name: str) -> bool:
        """Check if an agent's server is healthy via HTTP health endpoint.

        Results are cached for _HEALTH_CACHE_TTL seconds to avoid
        excessive health check traffic.

        Args:
            agent_name: Agent identifier to health-check.

        Returns:
            True if the agent server is reachable and reports healthy.
        """
        # Check cache first
        cached = self._health_cache.get(agent_name)
        if cached is not None:
            is_healthy, cached_at = cached
            if time.time() - cached_at < _HEALTH_CACHE_TTL:
                return is_healthy

        agent = self.get(agent_name)
        try:
            response = await self._http_client.get(f"{agent.server}/health")
            is_healthy = response.status_code == 200
            data = response.json()
            is_healthy = is_healthy and data.get("status") in (
                "available",
                "ok",
                "healthy",
            )
        except (httpx.HTTPError, Exception) as exc:
            logger.warning(
                "Health check failed for agent '%s' at %s: %s",
                agent_name,
                agent.server,
                exc,
            )
            is_healthy = False

        self._health_cache[agent_name] = (is_healthy, time.time())
        if not is_healthy:
            logger.warning("Agent '%s' is unhealthy", agent_name)
        return is_healthy

    def list_by_capability(self, capability: str) -> list[AgentConfig]:
        """Find all agents with a specific capability.

        Args:
            capability: Capability tag to search for (e.g., 'review', 'analyze').

        Returns:
            List of AgentConfig instances matching the capability.
        """
        matches = [
            agent for agent in self._agents.values() if capability in agent.capabilities
        ]
        logger.debug(
            "Found %d agents with capability '%s': %s",
            len(matches),
            capability,
            [a.name for a in matches],
        )
        return matches

    def list_all(self) -> list[AgentConfig]:
        """Return all registered agents.

        Returns:
            List of all AgentConfig instances.
        """
        return list(self._agents.values())

    @property
    def agent_names(self) -> list[str]:
        """Return all registered agent names."""
        return list(self._agents.keys())
