"""Safe expression evaluation for YAML workflow conditions.

Uses simpleeval library to evaluate condition strings without
exposing the full Python eval(). Supports dot-notation variable
access and severity-level ordinal comparisons.

Supported expressions:
    "review.severity >= 'high'"
    "classify.category != 'spam'"
    "score >= 7 and status == 'failed'"

Blocked: import, exec, eval, __dunder__, arbitrary function calls.
"""

import logging
from typing import Any

import simpleeval
from simpleeval import EvalWithCompoundTypes, InvalidExpression, NameNotDefined

logger = logging.getLogger(__name__)

# DoS prevention: block exponential explosions like 9**9**9
simpleeval.MAX_POWER = 4_000_000
simpleeval.MAX_STRING_LENGTH = 1_000

# Severity ordinal mapping — converts string comparisons to numeric
SEVERITY_ORDER: dict[str, int] = {
    "low": 0,
    "medium": 1,
    "high": 2,
    "critical": 3,
}

# Whitelisted safe functions available in expressions
_SAFE_FUNCTIONS: dict[str, object] = {
    "len": len,
    "str": str,
    "int": int,
    "float": float,
    "min": min,
    "max": max,
    "abs": abs,
}


def _flatten_context(context: dict[str, Any]) -> dict[str, Any]:
    """Flatten nested dicts into dot-notation keys for simpleeval.

    Also converts severity strings to ordinal integers for comparison.
    String values in SEVERITY_ORDER referenced via dot notation are
    replaced with their numeric equivalents.

    Args:
        context: Nested context dictionary from workflow state.

    Returns:
        Flat dictionary with dot-notation keys.
    """
    flat: dict[str, Any] = {}
    for key, value in context.items():
        if isinstance(value, dict):
            for sub_key, sub_value in value.items():
                dotted = f"{key}.{sub_key}"
                # Convert severity strings to ordinal values
                if isinstance(sub_value, str) and sub_value in SEVERITY_ORDER:
                    flat[dotted] = SEVERITY_ORDER[sub_value]
                else:
                    flat[dotted] = sub_value
        flat[key] = value
    return flat


def _normalize_expression(expr: str, flat_context: dict[str, Any]) -> str:
    """Normalize severity string literals in expressions to ordinal values.

    Converts expressions like "review.severity >= 'high'" to
    "review.severity >= 2" when severity literals are detected.

    Args:
        expr: Raw condition expression string.
        flat_context: Flattened context dictionary.

    Returns:
        Expression with severity literals replaced by ordinal integers.
    """
    normalized = expr
    for severity_str, severity_val in SEVERITY_ORDER.items():
        # Replace quoted severity strings with their ordinal values
        normalized = normalized.replace(f"'{severity_str}'", str(severity_val))
        normalized = normalized.replace(f'"{severity_str}"', str(severity_val))
    return normalized


def eval_condition(expr: str, context: dict[str, Any]) -> bool:
    """Safely evaluate a YAML workflow condition expression.

    Args:
        expr: Condition expression string from workflow YAML.
        context: Current workflow state dictionary (may be nested).

    Returns:
        Boolean result of expression evaluation.

    Raises:
        ValueError: If expression references unknown variables or has
                     invalid syntax.
    """
    flat = _flatten_context(context)
    normalized_expr = _normalize_expression(expr, flat)

    evaluator = EvalWithCompoundTypes(names=flat)
    evaluator.functions = _SAFE_FUNCTIONS

    try:
        result = evaluator.eval(normalized_expr)
        boolean_result = bool(result)
        logger.debug(
            "Condition '%s' evaluated to %s (context keys: %s)",
            expr,
            boolean_result,
            list(flat.keys()),
        )
        return boolean_result
    except NameNotDefined as exc:
        msg = f"Unknown variable in condition '{expr}': {exc}"
        logger.error(msg)
        raise ValueError(msg) from exc
    except InvalidExpression as exc:
        msg = f"Invalid condition syntax '{expr}': {exc}"
        logger.error(msg)
        raise ValueError(msg) from exc
    except Exception as exc:
        msg = f"Condition evaluation failed for '{expr}': {exc}"
        logger.error(msg)
        raise ValueError(msg) from exc
