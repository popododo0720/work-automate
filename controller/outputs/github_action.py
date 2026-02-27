"""GitHub PR interaction — comment posting and status updates via httpx.

Provides async operations for posting review comments, updating
commit statuses, and formatting review results as markdown.
"""

import logging
from typing import Any

import httpx

logger = logging.getLogger(__name__)

_GITHUB_API_BASE = "https://api.github.com"
_DEFAULT_TIMEOUT = 30.0


def _build_headers(token: str) -> dict[str, str]:
    """Build GitHub API request headers.

    Args:
        token: GitHub personal access token or app token.

    Returns:
        Headers dictionary with authorization and API version.
    """
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github.v3+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


async def post_review_comment(
    repo: str,
    pr_number: int,
    body: str,
    token: str,
) -> dict[str, Any]:
    """Post a comment on a GitHub Pull Request.

    Args:
        repo: Full repository name (e.g., 'owner/repo').
        pr_number: Pull request number.
        body: Markdown-formatted comment body.
        token: GitHub API token with repo access.

    Returns:
        GitHub API response data for the created comment.

    Raises:
        httpx.HTTPStatusError: If the API request fails.
    """
    url = f"{_GITHUB_API_BASE}/repos/{repo}/issues/{pr_number}/comments"
    headers = _build_headers(token)

    async with httpx.AsyncClient(timeout=_DEFAULT_TIMEOUT) as client:
        response = await client.post(
            url,
            json={"body": body},
            headers=headers,
        )
        response.raise_for_status()
        result = response.json()

    logger.info(
        "Posted review comment on %s #%d (comment_id=%s)",
        repo,
        pr_number,
        result.get("id"),
    )
    return result


async def update_pr_status(
    repo: str,
    sha: str,
    state: str,
    description: str,
    token: str,
    context: str = "work-automation/review",
    target_url: str | None = None,
) -> dict[str, Any]:
    """Update the commit status on a GitHub PR.

    Sets a status check on the specified commit SHA, which appears
    in the PR's checks section.

    Args:
        repo: Full repository name (e.g., 'owner/repo').
        sha: Commit SHA to update status for.
        state: Status state ('pending', 'success', 'failure', 'error').
        description: Short description shown in the status check.
        token: GitHub API token with repo:status access.
        context: Status check context/name identifier.
        target_url: Optional URL to link from the status check.

    Returns:
        GitHub API response data for the created status.

    Raises:
        httpx.HTTPStatusError: If the API request fails.
        ValueError: If state is not a valid GitHub status state.
    """
    valid_states = {"pending", "success", "failure", "error"}
    if state not in valid_states:
        raise ValueError(
            f"Invalid status state '{state}'. Must be one of: {valid_states}"
        )

    url = f"{_GITHUB_API_BASE}/repos/{repo}/statuses/{sha}"
    headers = _build_headers(token)

    payload: dict[str, str] = {
        "state": state,
        "description": description[:140],  # GitHub limits to 140 chars
        "context": context,
    }
    if target_url:
        payload["target_url"] = target_url

    async with httpx.AsyncClient(timeout=_DEFAULT_TIMEOUT) as client:
        response = await client.post(
            url,
            json=payload,
            headers=headers,
        )
        response.raise_for_status()
        result = response.json()

    logger.info(
        "Updated PR status on %s @ %s: %s (%s)",
        repo,
        sha[:8],
        state,
        description,
    )
    return result


def format_review_results(results: dict[str, Any]) -> str:
    """Format workflow review results as a GitHub-flavored markdown comment.

    Structures results from multiple agents into a readable PR comment
    with sections for each agent's findings.

    Args:
        results: Dictionary of step_id -> result data from workflow execution.

    Returns:
        Markdown-formatted string suitable for a PR comment.
    """
    lines: list[str] = []
    lines.append("## 🔍 Automated Code Review Results\n")

    # Summary section
    total_steps = len(results)
    errors = sum(1 for r in results.values() if isinstance(r, dict) and r.get("error"))
    skipped = sum(
        1 for r in results.values() if isinstance(r, dict) and r.get("skipped")
    )
    successful = total_steps - errors - skipped

    if errors == 0:
        lines.append("✅ **All checks passed**\n")
    else:
        lines.append(f"⚠️ **{errors} check(s) encountered issues**\n")

    lines.append(
        f"| Status | Count |\n"
        f"|--------|-------|\n"
        f"| ✅ Passed | {successful} |\n"
        f"| ❌ Errors | {errors} |\n"
        f"| ⏭️ Skipped | {skipped} |\n"
    )

    # Detailed results per step
    lines.append("\n### Detailed Results\n")

    for step_id, result in results.items():
        if not isinstance(result, dict):
            continue

        if result.get("skipped"):
            lines.append(f"#### ⏭️ {step_id}\n")
            lines.append("_Skipped (condition not met)_\n")
            continue

        if result.get("error"):
            lines.append(f"#### ❌ {step_id}\n")
            lines.append(f"**Error:** {result['error']}\n")
            continue

        lines.append(f"#### ✅ {step_id}\n")

        # Render findings if present
        findings = result.get("findings", result.get("data", {}))
        if isinstance(findings, dict):
            for finding_key, finding_val in findings.items():
                if isinstance(finding_val, list):
                    lines.append(f"**{finding_key}:**\n")
                    for item in finding_val:
                        lines.append(f"- {item}\n")
                elif isinstance(finding_val, str):
                    lines.append(f"**{finding_key}:** {finding_val}\n")
                else:
                    lines.append(f"**{finding_key}:** `{finding_val}`\n")
        elif isinstance(findings, str):
            lines.append(f"{findings}\n")
        elif isinstance(findings, list):
            for item in findings:
                lines.append(f"- {item}\n")

        lines.append("")

    # Footer
    lines.append("\n---\n")
    lines.append(
        "_Generated by [Work Automation Platform]"
        "(https://github.com/work-automation-platform) "
        "| Powered by multi-agent AI pipeline_"
    )

    return "\n".join(lines)
