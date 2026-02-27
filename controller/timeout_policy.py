"""Three-tier timeout policy for workflow orchestration.

Provides immutable timeout configuration with global, workflow, and
step-level overrides. Loaded from YAML workflow definitions.
"""

import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TimeoutPolicy:
    """Immutable timeout policy with global/workflow/step override hierarchy.

    Attributes:
        default_timeout: Default per-step timeout in seconds (5 min).
        total_workflow_timeout: Maximum wall-clock time for entire workflow (20 min).
    """

    default_timeout: int = 300
    total_workflow_timeout: int = 1200

    def step_timeout(self, step_config: dict[str, Any]) -> int:
        """Determine timeout for a specific step.

        Priority: step-level config > workflow default.

        Args:
            step_config: Step configuration dictionary from YAML DAG definition.

        Returns:
            Timeout value in seconds for this step.
        """
        timeout = step_config.get("timeout", self.default_timeout)
        logger.debug(
            "Step '%s' timeout: %ds (default: %ds)",
            step_config.get("id", "unknown"),
            timeout,
            self.default_timeout,
        )
        return timeout

    def override(self, **kwargs: int) -> "TimeoutPolicy":
        """Create a new policy with selectively overridden values.

        Args:
            **kwargs: Fields to override (default_timeout, total_workflow_timeout).

        Returns:
            New TimeoutPolicy instance with specified overrides applied.
        """
        return TimeoutPolicy(
            default_timeout=kwargs.get("default_timeout", self.default_timeout),
            total_workflow_timeout=kwargs.get(
                "total_workflow_timeout", self.total_workflow_timeout
            ),
        )

    @classmethod
    def from_yaml(cls, config: dict[str, Any]) -> "TimeoutPolicy":
        """Construct a TimeoutPolicy from a parsed YAML workflow definition.

        Args:
            config: Top-level workflow configuration dictionary containing
                     an optional 'timeout_policy' section.

        Returns:
            TimeoutPolicy populated from config, falling back to defaults.
        """
        policy = config.get("timeout_policy", {})
        instance = cls(
            default_timeout=policy.get("default_timeout", 300),
            total_workflow_timeout=policy.get("total_workflow_timeout", 1200),
        )
        logger.info(
            "Loaded timeout policy: default=%ds, total=%ds",
            instance.default_timeout,
            instance.total_workflow_timeout,
        )
        return instance
