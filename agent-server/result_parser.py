"""Parse and validate LLM output from Claude Code and Codex CLI backends.

Handles JSON and non-JSON outputs gracefully, extracting structured results,
token usage statistics, and cost information from CLI stdout.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class TokenUsage(BaseModel):
    """Token usage statistics from an LLM invocation."""

    input_tokens: int = Field(
        ge=0,
        description="Number of input (prompt) tokens consumed.",
    )
    output_tokens: int = Field(
        ge=0,
        description="Number of output (completion) tokens generated.",
    )
    cache_read_tokens: int = Field(
        default=0,
        ge=0,
        description="Number of tokens served from prompt cache.",
    )


class ParsedResult(BaseModel):
    """Structured result from parsing LLM CLI output.

    Attributes:
        content: The parsed result content — either a dict (when valid JSON)
            or a raw string (fallback for non-JSON output).
        usage: Token usage statistics, if available in the output.
        model: The model identifier used for the invocation, if available.
        cost_usd: Estimated cost in USD for this invocation, if available.
        raw_output: The original unmodified stdout string for debugging.
    """

    content: dict[str, Any] | str = Field(
        description="Parsed result content: dict for valid JSON, str for raw text.",
    )
    usage: TokenUsage | None = Field(
        default=None,
        description="Token usage statistics, if available.",
    )
    model: str | None = Field(
        default=None,
        description="Model identifier used for the invocation.",
    )
    cost_usd: float | None = Field(
        default=None,
        ge=0.0,
        description="Estimated cost in USD for this invocation.",
    )
    raw_output: str = Field(
        description="Original unmodified stdout string.",
    )


def _try_parse_json(text: str) -> dict[str, Any] | None:
    """Attempt to parse a string as JSON.

    Handles common edge cases:
    - Leading/trailing whitespace
    - Markdown JSON code fences (```json ... ```)
    - Multiple JSON objects (takes the first valid one)

    Args:
        text: The raw text to attempt JSON parsing on.

    Returns:
        A parsed dict if successful, None otherwise.
    """
    cleaned = text.strip()

    if not cleaned:
        return None

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except (json.JSONDecodeError, ValueError):
        pass

    fence_pattern = re.compile(r"```(?:json)?\s*\n?(.*?)\n?\s*```", re.DOTALL)
    match = fence_pattern.search(cleaned)
    if match:
        try:
            parsed = json.loads(match.group(1).strip())
            if isinstance(parsed, dict):
                return parsed
        except (json.JSONDecodeError, ValueError):
            pass

    brace_start = cleaned.find("{")
    brace_end = cleaned.rfind("}")
    if brace_start != -1 and brace_end > brace_start:
        candidate = cleaned[brace_start : brace_end + 1]
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except (json.JSONDecodeError, ValueError):
            pass

    return None


def _extract_usage(data: dict[str, Any]) -> TokenUsage | None:
    """Extract token usage from a parsed Claude Code JSON response.

    Claude Code --output-format json includes usage in the top-level 'usage' key
    or nested under 'result.usage'.

    Args:
        data: The parsed JSON dict from CLI output.

    Returns:
        A TokenUsage instance if usage data is found, None otherwise.
    """
    usage_data: dict[str, Any] | None = None

    if "usage" in data and isinstance(data["usage"], dict):
        usage_data = data["usage"]
    elif "result" in data and isinstance(data["result"], dict):
        result = data["result"]
        if "usage" in result and isinstance(result["usage"], dict):
            usage_data = result["usage"]

    if usage_data is None:
        return None

    input_tokens = usage_data.get("input_tokens", 0)
    output_tokens = usage_data.get("output_tokens", 0)
    cache_read = usage_data.get("cache_read_tokens", 0)

    if not isinstance(input_tokens, int):
        try:
            input_tokens = int(input_tokens)
        except (ValueError, TypeError):
            input_tokens = 0
    if not isinstance(output_tokens, int):
        try:
            output_tokens = int(output_tokens)
        except (ValueError, TypeError):
            output_tokens = 0
    if not isinstance(cache_read, int):
        try:
            cache_read = int(cache_read)
        except (ValueError, TypeError):
            cache_read = 0

    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read,
    )


def _extract_model(data: dict[str, Any]) -> str | None:
    """Extract model identifier from parsed CLI output.

    Args:
        data: The parsed JSON dict from CLI output.

    Returns:
        The model string if found, None otherwise.
    """
    if "model" in data and isinstance(data["model"], str):
        return data["model"]
    if "result" in data and isinstance(data["result"], dict):
        return data["result"].get("model")
    return None


def _extract_cost(data: dict[str, Any]) -> float | None:
    """Extract cost in USD from parsed CLI output.

    Args:
        data: The parsed JSON dict from CLI output.

    Returns:
        The cost as a float if found, None otherwise.
    """
    for key in ("cost_usd", "cost", "total_cost"):
        if key in data:
            try:
                return float(data[key])
            except (ValueError, TypeError):
                continue
    if "result" in data and isinstance(data["result"], dict):
        result = data["result"]
        for key in ("cost_usd", "cost", "total_cost"):
            if key in result:
                try:
                    return float(result[key])
                except (ValueError, TypeError):
                    continue
    return None


def _extract_content(data: dict[str, Any]) -> dict[str, Any] | str:
    """Extract the main content payload from a Claude Code JSON response.

    Claude Code --output-format json wraps the actual response in a 'result' key.
    This function unwraps it, falling back to the full dict if 'result' is absent.

    Args:
        data: The parsed JSON dict from CLI output.

    Returns:
        The content payload (dict or string).
    """
    if "result" in data:
        result = data["result"]
        if isinstance(result, str):
            inner = _try_parse_json(result)
            return inner if inner is not None else result
        if isinstance(result, dict):
            return result

    stripped = {
        k: v
        for k, v in data.items()
        if k
        not in (
            "usage",
            "model",
            "cost_usd",
            "cost",
            "total_cost",
            "is_error",
            "duration_ms",
            "session_id",
            "num_turns",
        )
    }
    return stripped if stripped else data


def parse_claude_output(stdout: str) -> ParsedResult:
    """Parse output from Claude Code CLI (--output-format json).

    Handles the Claude Code JSON envelope which typically contains:
    - result: the actual LLM response (string or object)
    - usage: token usage statistics
    - model: model identifier
    - cost_usd: invocation cost

    Falls back gracefully if stdout is not valid JSON by wrapping the raw
    text in a result dict.

    Args:
        stdout: Raw stdout string from the Claude Code CLI process.

    Returns:
        A ParsedResult with extracted content, usage, model, and cost.
    """
    data = _try_parse_json(stdout)

    if data is None:
        logger.warning(
            "Claude Code output is not valid JSON (length=%d), using raw text fallback",
            len(stdout),
        )
        return ParsedResult(
            content={"raw_text": stdout.strip()}
            if stdout.strip()
            else {"raw_text": ""},
            usage=None,
            model=None,
            cost_usd=None,
            raw_output=stdout,
        )

    content = _extract_content(data)

    if isinstance(content, str):
        inner_json = _try_parse_json(content)
        if inner_json is not None:
            content = inner_json

    usage = _extract_usage(data)
    model = _extract_model(data)
    cost_usd = _extract_cost(data)

    logger.info(
        "Parsed Claude Code output: model=%s, usage=%s, cost=$%s",
        model,
        f"{usage.input_tokens}in/{usage.output_tokens}out" if usage else "N/A",
        f"{cost_usd:.6f}" if cost_usd is not None else "N/A",
    )

    return ParsedResult(
        content=content,
        usage=usage,
        model=model,
        cost_usd=cost_usd,
        raw_output=stdout,
    )


def parse_codex_output(stdout: str) -> ParsedResult:
    """Parse output from Codex CLI.

    Codex CLI output format may differ from Claude Code. This parser handles:
    - JSON output with 'response' or 'output' top-level keys
    - Plain text output (wrapped in a result dict)
    - Streaming output where the last line is the final result

    Args:
        stdout: Raw stdout string from the Codex CLI process.

    Returns:
        A ParsedResult with extracted content and metadata.
    """
    data = _try_parse_json(stdout)

    if data is None:
        lines = stdout.strip().splitlines()
        if lines:
            last_line = lines[-1].strip()
            last_parsed = _try_parse_json(last_line)
            if last_parsed is not None:
                data = last_parsed

    if data is None:
        logger.warning(
            "Codex output is not valid JSON (length=%d), using raw text fallback",
            len(stdout),
        )
        return ParsedResult(
            content={"raw_text": stdout.strip()}
            if stdout.strip()
            else {"raw_text": ""},
            usage=None,
            model="codex",
            cost_usd=0.0,
            raw_output=stdout,
        )

    content: dict[str, Any] | str
    if "response" in data:
        resp = data["response"]
        if isinstance(resp, str):
            inner = _try_parse_json(resp)
            content = inner if inner is not None else resp
        elif isinstance(resp, dict):
            content = resp
        else:
            content = data
    elif "output" in data:
        out = data["output"]
        if isinstance(out, str):
            inner = _try_parse_json(out)
            content = inner if inner is not None else out
        elif isinstance(out, dict):
            content = out
        else:
            content = data
    else:
        content = _extract_content(data)

    usage = _extract_usage(data)
    model = _extract_model(data) or "codex"
    cost_usd = _extract_cost(data) or 0.0

    logger.info(
        "Parsed Codex output: model=%s, content_type=%s",
        model,
        type(content).__name__,
    )

    return ParsedResult(
        content=content,
        usage=usage,
        model=model,
        cost_usd=cost_usd,
        raw_output=stdout,
    )
