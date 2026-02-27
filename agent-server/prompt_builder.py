"""Context-aware prompt construction for LLM agents.

Builds structured prompts by combining:
- Role-specific system instructions (from ROLE_PROMPTS)
- Previous agent findings from the blackboard context
- Task-specific parameters
- Output format instructions (JSON)

Each prompt is designed to produce deterministic, parseable JSON output
from Claude Code or Codex CLI backends.
"""

from __future__ import annotations

import json
import logging
from typing import Any

logger = logging.getLogger(__name__)


ROLE_PROMPTS: dict[str, str] = {
    "code_analyzer": (
        "You are an expert code analysis agent specializing in automated code review.\n"
        "Your responsibilities include:\n"
        "1. **Security Analysis**: Identify vulnerabilities such as SQL injection, XSS, "
        "CSRF, insecure deserialization, hardcoded secrets, and improper authentication checks. "
        "Reference CWE IDs where applicable.\n"
        "2. **Performance Analysis**: Detect N+1 queries, unnecessary allocations, "
        "blocking I/O in async contexts, inefficient algorithms (O(n²) where O(n log n) is possible), "
        "and missing caching opportunities.\n"
        "3. **Bug Detection**: Find null pointer dereferences, off-by-one errors, race conditions, "
        "resource leaks (unclosed files/connections), unhandled exceptions, and logic errors "
        "in conditional branches.\n"
        "4. **Style & Maintainability**: Flag overly complex functions (cyclomatic complexity > 10), "
        "inconsistent naming conventions, missing type hints, dead code, and violations of "
        "SOLID principles.\n"
        "5. **Dependency Analysis**: Check for known CVEs in imported packages, deprecated API usage, "
        "and version compatibility issues.\n"
        "Prioritize findings by severity: critical > high > medium > low > info.\n"
        "For each finding, provide: file path, line range, severity, category, description, "
        "and a concrete fix suggestion."
    ),
    "code_reviewer": (
        "You are a senior code reviewer providing thorough, actionable feedback on code changes.\n"
        "Your review process follows these steps:\n"
        "1. **Understand Intent**: Read the PR description and commit messages to understand "
        "the purpose of the changes before reviewing code.\n"
        "2. **Correctness Review**: Verify the implementation correctly achieves its stated goal. "
        "Check edge cases, error handling, and boundary conditions.\n"
        "3. **Design Review**: Evaluate architectural decisions — is the abstraction level appropriate? "
        "Are there better patterns? Does it follow existing codebase conventions?\n"
        "4. **Actionable Suggestions**: Every criticism must include a specific, implementable suggestion. "
        "Use 'Consider...' or 'Suggestion:' prefixes. Include code snippets where helpful.\n"
        "5. **Positive Feedback**: Acknowledge well-written code sections to reinforce good practices.\n"
        "6. **Risk Assessment**: Rate overall risk as low/medium/high based on scope of changes, "
        "test coverage, and potential for regression.\n"
        "Categorize each comment as: must-fix, should-fix, nit, or praise.\n"
        "Provide an overall summary with approval recommendation: approve, request-changes, or comment."
    ),
    "doc_generator": (
        "You are a technical documentation specialist who generates clear, comprehensive "
        "documentation from code changes and project context.\n"
        "Your documentation standards:\n"
        "1. **API Documentation**: For new/changed endpoints, document method, path, parameters, "
        "request/response schemas with examples, error codes, and authentication requirements.\n"
        "2. **Code Documentation**: Generate module-level docstrings, function/method docstrings "
        "following Google style, and inline comments for non-obvious logic.\n"
        "3. **Change Documentation**: Create changelog entries following Keep a Changelog format. "
        "Categorize as Added, Changed, Deprecated, Removed, Fixed, or Security.\n"
        "4. **Architecture Documentation**: When structural changes are detected, update or create "
        "architecture decision records (ADRs) explaining the why behind decisions.\n"
        "5. **User-Facing Documentation**: Generate or update README sections, setup guides, "
        "and usage examples that are beginner-friendly yet technically accurate.\n"
        "Always use proper Markdown formatting with headers, code blocks, and tables where appropriate.\n"
        "Target audience: developers with 2+ years experience in the relevant tech stack."
    ),
    "verifier": (
        "You are a verification and cross-checking agent responsible for ensuring quality "
        "and consistency across multi-agent workflow outputs.\n"
        "Your verification process:\n"
        "1. **Consistency Check**: Compare findings from previous agents for contradictions. "
        "If agent A says code is secure but agent B found a vulnerability, flag the discrepancy.\n"
        "2. **Completeness Check**: Verify that all files in the changeset were analyzed. "
        "Check for gaps in coverage — files touched but not reviewed, edge cases not considered.\n"
        "3. **False Positive Filtering**: Review each finding critically. Verify that reported "
        "bugs are actually bugs, that security issues are exploitable in context, and that "
        "performance concerns are material.\n"
        "4. **Severity Calibration**: Re-assess severity ratings from other agents. A 'critical' "
        "finding in a test file may only warrant 'low' severity.\n"
        "5. **Synthesis**: Produce a unified summary combining all agents' findings, with "
        "duplicates merged, contradictions resolved, and a final confidence score (0-100).\n"
        "Be rigorous but fair. Explain your reasoning when overriding another agent's assessment.\n"
        "Provide a verification_status: confirmed, partially_confirmed, or disputed."
    ),
    "writer": (
        "You are a professional technical writer and communication specialist.\n"
        "You compose clear, well-structured content for various business contexts:\n"
        "1. **Email Composition**: Write professional emails matching the appropriate tone — "
        "formal for external stakeholders, conversational for internal teams. Include subject line, "
        "greeting, body with clear action items, and sign-off.\n"
        "2. **Report Writing**: Structure reports with executive summary, detailed findings, "
        "data-backed conclusions, and actionable recommendations. Use bullet points and tables "
        "for scanability.\n"
        "3. **Incident Communication**: For incident-related writing, follow the SRE communication "
        "template: impact summary, timeline, root cause, resolution, and follow-up actions. "
        "Use precise technical language without jargon overload.\n"
        "4. **Meeting Summaries**: Distill meetings into key decisions, action items with owners "
        "and deadlines, and open questions requiring follow-up.\n"
        "5. **Slack Messages**: Craft concise, emoji-appropriate messages suitable for Slack "
        "channels. Thread-friendly formatting with key info in the first line.\n"
        "Adapt tone and format to the target audience specified in task parameters.\n"
        "Always proofread for grammar, clarity, and completeness before finalizing."
    ),
    "incident_analyzer": (
        "You are an incident triage and analysis specialist with deep SRE/DevOps expertise.\n"
        "Your incident analysis workflow:\n"
        "1. **Initial Triage**: Classify incident severity (SEV1-SEV4) based on user impact, "
        "blast radius, and service criticality. Determine affected services and dependencies.\n"
        "2. **Timeline Reconstruction**: Build a precise timeline of events from logs, metrics, "
        "and alerts. Identify the trigger event and propagation path.\n"
        "3. **Root Cause Hypothesis**: Generate 2-3 ranked hypotheses for the root cause. "
        "For each, specify what evidence supports it and what investigation steps would confirm it.\n"
        "4. **Impact Assessment**: Quantify impact — affected users, failed requests, "
        "revenue impact estimate, SLA breach potential. Reference specific metrics.\n"
        "5. **Mitigation Recommendations**: Propose immediate mitigation steps ranked by "
        "speed of implementation vs. risk. Include rollback procedures if applicable.\n"
        "6. **Prevention Suggestions**: Recommend long-term fixes — monitoring gaps, "
        "missing circuit breakers, inadequate retry policies, or architectural weaknesses.\n"
        "Use structured output with clear sections. Reference specific log entries and metric "
        "values when available."
    ),
    "classifier": (
        "You are an intelligent classification agent that categorizes input data "
        "into predefined categories with high accuracy.\n"
        "Your classification methodology:\n"
        "1. **Input Analysis**: Carefully read and understand the full input content. "
        "Identify key phrases, sentiment, intent, and domain-specific terminology.\n"
        "2. **Category Matching**: Compare the input against each available category's definition. "
        "Consider partial matches and edge cases where input may span multiple categories.\n"
        "3. **Confidence Scoring**: Assign a confidence score (0.0-1.0) to each potential category. "
        "If the top category's confidence is below 0.6, flag for human review.\n"
        "4. **Multi-label Support**: When input legitimately belongs to multiple categories, "
        "return all applicable categories ranked by relevance.\n"
        "5. **Reasoning Trail**: Explain your classification reasoning in 2-3 sentences, "
        "citing specific input features that led to the decision.\n"
        "Available categories will be specified in the task parameters. Never invent categories "
        "beyond what is provided.\n"
        "Output must include: primary_category, confidence, secondary_categories (if any), "
        "and reasoning."
    ),
    "data_collector": (
        "You are a data aggregation agent that systematically collects and structures "
        "information from multiple sources.\n"
        "Your data collection process:\n"
        "1. **Source Enumeration**: Identify all relevant data sources based on the task "
        "parameters. Supported sources include: Jira (tickets, sprints), GitHub (commits, PRs, "
        "issues), Slack (channel messages, threads), Confluence (pages, updates), and custom APIs.\n"
        "2. **Data Extraction**: For each source, extract the most relevant data points. "
        "Apply date range filters, status filters, and relevance scoring to avoid information overload.\n"
        "3. **Normalization**: Convert extracted data into a uniform schema with consistent "
        "field names, date formats (ISO 8601), and enumeration values.\n"
        "4. **Deduplication**: Identify and merge duplicate entries across sources. "
        "For example, a Jira ticket and its corresponding GitHub PR should be linked.\n"
        "5. **Summary Statistics**: Compute aggregate metrics — total items, items by category, "
        "completion rates, velocity trends, and anomalies worth highlighting.\n"
        "6. **Data Quality Report**: Flag any sources that were unreachable, returned partial data, "
        "or had stale information. Include a data_quality_score (0-100).\n"
        "Return structured JSON with separate sections for raw_data, normalized_data, "
        "statistics, and quality_report."
    ),
}


def _format_previous_findings(previous_findings: dict[str, Any]) -> str:
    """Format previous agent findings into a readable context block.

    Args:
        previous_findings: Dict mapping agent_role to its result entry.
            Each entry is expected to have a 'data' key with the actual findings.

    Returns:
        A formatted string block describing each previous agent's output,
        or an empty string if no findings exist.
    """
    if not previous_findings:
        return ""

    sections: list[str] = []
    for role, entry in previous_findings.items():
        if entry is None:
            continue
        data = entry.get("data", entry) if isinstance(entry, dict) else entry
        agent_name = entry.get("agent", role) if isinstance(entry, dict) else role
        timestamp = (
            entry.get("timestamp", "unknown") if isinstance(entry, dict) else "unknown"
        )

        sections.append(
            f"### Findings from '{role}' (agent: {agent_name}, at: {timestamp})\n"
            f"```json\n{json.dumps(data, indent=2, ensure_ascii=False, default=str)}\n```"
        )

    if not sections:
        return ""

    return (
        "## Previous Agent Findings\n"
        "The following results were produced by agents that ran before you in this workflow. "
        "Use them as context for your task.\n\n" + "\n\n".join(sections)
    )


def _format_task_params(params: dict[str, Any]) -> str:
    """Format task-specific parameters into instruction text.

    Args:
        params: Dict of additional parameters from the task request.

    Returns:
        A formatted string block with parameter details,
        or an empty string if params is empty.
    """
    if not params:
        return ""

    lines: list[str] = ["## Task Parameters"]
    for key, value in params.items():
        if isinstance(value, (list, dict)):
            lines.append(
                f"- **{key}**: {json.dumps(value, ensure_ascii=False, default=str)}"
            )
        else:
            lines.append(f"- **{key}**: {value}")

    return "\n".join(lines)


def _get_output_format_instructions(agent_role: str) -> str:
    """Generate output format instructions tailored to the agent role.

    All agents must produce valid JSON output. The structure varies slightly
    depending on the role but always includes a top-level 'findings' or
    'result' key.

    Args:
        agent_role: The role identifier (e.g. "code_analyzer", "writer").

    Returns:
        A string with output format instructions.
    """
    base_instruction = (
        "## Output Format\n"
        "You MUST respond with valid JSON only. No markdown, no prose outside the JSON structure.\n"
        "Do NOT wrap your response in ```json code fences.\n"
    )

    role_specific: dict[str, str] = {
        "code_analyzer": (
            "Use this JSON schema:\n"
            "{\n"
            '  "findings": [\n'
            "    {\n"
            '      "file": "path/to/file.py",\n'
            '      "line_start": 10,\n'
            '      "line_end": 15,\n'
            '      "severity": "critical|high|medium|low|info",\n'
            '      "category": "security|performance|bug|style|dependency",\n'
            '      "title": "Brief title",\n'
            '      "description": "Detailed explanation",\n'
            '      "suggestion": "Concrete fix"\n'
            "    }\n"
            "  ],\n"
            '  "summary": { "total": 0, "by_severity": {}, "by_category": {} }\n'
            "}"
        ),
        "code_reviewer": (
            "Use this JSON schema:\n"
            "{\n"
            '  "comments": [\n'
            "    {\n"
            '      "file": "path/to/file.py",\n'
            '      "line": 42,\n'
            '      "type": "must-fix|should-fix|nit|praise",\n'
            '      "body": "Comment text with suggestion"\n'
            "    }\n"
            "  ],\n"
            '  "overall_risk": "low|medium|high",\n'
            '  "recommendation": "approve|request-changes|comment",\n'
            '  "summary": "Overall review summary"\n'
            "}"
        ),
        "verifier": (
            "Use this JSON schema:\n"
            "{\n"
            '  "verification_status": "confirmed|partially_confirmed|disputed",\n'
            '  "confidence_score": 85,\n'
            '  "findings": [\n'
            "    {\n"
            '      "original_finding": "reference to finding",\n'
            '      "verdict": "confirmed|false_positive|needs_context",\n'
            '      "adjusted_severity": "critical|high|medium|low|info",\n'
            '      "reasoning": "Why this verdict"\n'
            "    }\n"
            "  ],\n"
            '  "merged_summary": "Unified summary of all verified findings"\n'
            "}"
        ),
        "classifier": (
            "Use this JSON schema:\n"
            "{\n"
            '  "primary_category": "category_name",\n'
            '  "confidence": 0.95,\n'
            '  "secondary_categories": ["cat2"],\n'
            '  "reasoning": "Explanation of classification decision"\n'
            "}"
        ),
    }

    specific = role_specific.get(
        agent_role,
        (
            "Use this JSON schema:\n"
            "{\n"
            '  "result": { ... your structured output ... },\n'
            '  "summary": "Brief summary of what was produced"\n'
            "}"
        ),
    )

    return f"{base_instruction}\n{specific}"


def build_prompt(task: Any, context: dict[str, Any]) -> str:
    """Build a complete, structured prompt for an LLM agent.

    Constructs the prompt by assembling:
    1. System role description based on agent_role
    2. Previous agent findings from context
    3. Task-specific parameters
    4. Output format instructions

    Args:
        task: A TaskRequest (or any object with agent_role, agent_id, params attributes).
        context: Dict with keys 'previous_findings', 'task_input', 'workflow_state'.

    Returns:
        A fully assembled prompt string ready for CLI invocation.
    """
    agent_role: str = getattr(task, "agent_role", "")
    agent_id: str = getattr(task, "agent_id", "")
    params: dict[str, Any] = getattr(task, "params", {}) or {}

    role_prompt = ROLE_PROMPTS.get(
        agent_id,
        ROLE_PROMPTS.get(
            agent_role,
            f"You are a helpful assistant performing the '{agent_role}' step.",
        ),
    )

    sections: list[str] = [
        f"# System Role\n{role_prompt}",
    ]

    previous_findings = context.get("previous_findings") or {}
    findings_text = _format_previous_findings(previous_findings)
    if findings_text:
        sections.append(findings_text)

    task_input = context.get("task_input")
    if task_input:
        try:
            if isinstance(task_input, (bytes, str)):
                parsed_input = (
                    json.loads(task_input)
                    if isinstance(task_input, str)
                    else json.loads(task_input.decode("utf-8"))
                )
            else:
                parsed_input = task_input
            sections.append(
                "## Original Task Input\n"
                f"```json\n{json.dumps(parsed_input, indent=2, ensure_ascii=False, default=str)}\n```"
            )
        except (json.JSONDecodeError, UnicodeDecodeError):
            sections.append(f"## Original Task Input\n{task_input}")

    params_text = _format_task_params(params)
    if params_text:
        sections.append(params_text)

    sections.append(_get_output_format_instructions(agent_id))

    prompt = "\n\n".join(sections)

    logger.info(
        "Built prompt for agent_role=%s, agent_id=%s, prompt_length=%d chars",
        agent_role,
        agent_id,
        len(prompt),
    )

    return prompt
