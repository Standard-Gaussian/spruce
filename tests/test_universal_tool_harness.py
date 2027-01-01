"""Pure-CPU comprehensive stress suite for the Universal Tool-Calling Engine & Agent Harness.

Strictly 100% CPU / zero GPU / zero MLX model loading (< 5 seconds total):
  1. Universal 6-dialect parser (``extract_universal_tool_calls``):
     Qwen/Hermes (including stop-truncated), Gemma-4 native (bare keys, ``<|"|>`` nested
     dicts/lists, stop-truncated), Muse-Glimmer ``XML_ATEM`` (prefixed/unprefixed/self-closing),
     Llama 3 / Mistral ``[TOOL_CALLS]``, Anthropic XML & JSON ``tool_use``, OpenAI JSON / fenced
     fallback (strictly matching ``{"name", "arguments"}`` with zero prose/data false positives).
  2. ``StreamingToolCallExtractor`` incremental 1-to-5 char chunking across Qwen, Gemma-4,
     ``XML_ATEM``, and ``[TOOL_CALLS]`` + live ASGI mid-stream speculative prefetch proof.
  3. Schema-aware ``coerce_and_validate_arguments``: safe unambiguous alias mapping, strict type
     coercion, harmless null/empty extra-key stripping, and crisp 1-line schema rejections.
  4. Atomic ``.json`` & ``.py`` write guards in ``write_file`` and ``edit_file``, trailing-whitespace
     normalized ``edit_file`` fallback, and first-class built-in ``list_dir``.
  5. ``DynamicToolRouter``: ``< 2 ms`` BM25 retrieval over 60 MCP + workspace tools, ``> 12``
     tool threshold, and immutable Block 0 + tail-only ``<retrieved_tools>`` injection preserving
     100% byte-identical prefixes across multi-turn & multi-topic ``SGAgent`` runs.
  6. Full multi-turn ``SGAgent`` E2E simulations: Gemma-4 dialect, Qwen dialect with alias/type
     mistakes on custom executors, and broken-JSON write-guard self-healing!
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import pytest

from sg_infer.harness.agent_loop import (
    _SHELL_QUOTING_HINT,
    _TRUNCATED_TOOL_CALL_RECOVERY_MESSAGE,
    SGAgent,
    _salvage_inline_tool_calls,
)
from sg_infer.harness.tool_protocol import (
    DEFAULT_PINNED_CORE_TOOLS,
    DynamicToolRouter,
    StreamingToolCallExtractor,
    coerce_and_validate_arguments,
    extract_universal_tool_calls,
    repair_tool_call_json,
)
from sg_infer.harness.tools import (
    ToolPolicy,
    ToolRegistry,
    normalize_file_content_for_write,
    validate_file_content_syntax,
)
from sg_infer.server.app import GenerationRequest, MockBackend, create_app
from sg_infer.server.prefix_cache import RadixPrefixCache
from sg_infer.types import ToolCallResult


def _make_call(name: str, arguments: Any, call_id: str = "c1") -> ToolCallResult:
    return ToolCallResult(id=call_id, name=name, arguments=arguments, dialect="json")


def _make_mcp_tool(
    name: str,
    description: str,
    props: dict[str, dict[str, Any]],
    required: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": props,
                "required": sorted(required or []),
                "additionalProperties": False,
            },
        },
    }


def _build_60_tool_catalog(tmp_path: Path) -> list[dict[str, Any]]:
    """Build a realistic 60-tool catalog: 6 core workspace tools + 54 diverse MCP tools."""
    registry = ToolRegistry(ToolPolicy(workspace_root=tmp_path))
    core_only = [
        t
        for t in registry.to_openai_tools()
        if t["function"]["name"] in DEFAULT_PINNED_CORE_TOOLS
    ]
    assert len(core_only) == 6

    mcp_specs: list[tuple[str, str, dict[str, dict[str, Any]], list[str]]] = [
        # Stripe / Billing (6)
        (
            "mcp_stripe_refund_invoice",
            "Issue a full or partial refund for a paid Stripe customer invoice.",
            {"invoice_id": {"type": "string", "description": "Stripe invoice ID"}, "amount_cents": {"type": "integer"}},
            ["invoice_id"],
        ),
        (
            "mcp_stripe_list_invoices",
            "List customer invoices and payment statuses from Stripe billing.",
            {"customer_id": {"type": "string"}, "limit": {"type": "integer"}},
            ["customer_id"],
        ),
        (
            "mcp_stripe_create_subscription",
            "Create a recurring Stripe billing subscription for a customer.",
            {"customer_id": {"type": "string"}, "price_id": {"type": "string"}},
            ["customer_id", "price_id"],
        ),
        (
            "mcp_stripe_cancel_subscription",
            "Cancel an active Stripe subscription immediately or at period end.",
            {"subscription_id": {"type": "string"}},
            ["subscription_id"],
        ),
        (
            "mcp_stripe_get_balance",
            "Fetch current available and pending Stripe account balance.",
            {},
            [],
        ),
        (
            "mcp_stripe_create_coupon",
            "Create a discount coupon code in Stripe.",
            {"code": {"type": "string"}, "percent_off": {"type": "number"}},
            ["code", "percent_off"],
        ),
        # Jira / Issue Tracking (6)
        (
            "mcp_jira_create_issue",
            "Create a new Jira ticket or bug issue in a project board.",
            {"project": {"type": "string"}, "summary": {"type": "string"}, "priority": {"type": "string"}},
            ["project", "summary"],
        ),
        (
            "mcp_jira_transition_issue",
            "Move a Jira ticket to a new workflow status such as Done or In Progress.",
            {"issue_key": {"type": "string"}, "status": {"type": "string"}},
            ["issue_key", "status"],
        ),
        (
            "mcp_jira_search_issues",
            "Search Jira issues using JQL query filters.",
            {"jql": {"type": "string"}},
            ["jql"],
        ),
        (
            "mcp_jira_add_comment",
            "Append a comment note to an existing Jira ticket.",
            {"issue_key": {"type": "string"}, "body": {"type": "string"}},
            ["issue_key", "body"],
        ),
        (
            "mcp_jira_assign_issue",
            "Assign a Jira issue to a team engineer.",
            {"issue_key": {"type": "string"}, "assignee": {"type": "string"}},
            ["issue_key", "assignee"],
        ),
        (
            "mcp_jira_list_sprints",
            "List active and upcoming Agile sprints on a Jira board.",
            {"board_id": {"type": "integer"}},
            ["board_id"],
        ),
        # Postgres / SQL Database (6)
        (
            "mcp_postgres_run_query",
            "Execute a read-only SQL SELECT query against the PostgreSQL analytics database.",
            {"sql": {"type": "string"}, "max_rows": {"type": "integer"}},
            ["sql"],
        ),
        (
            "mcp_postgres_describe_table",
            "Inspect column names, types, and indexes of a PostgreSQL table schema.",
            {"table_name": {"type": "string"}},
            ["table_name"],
        ),
        (
            "mcp_postgres_explain_plan",
            "Run EXPLAIN ANALYZE on a PostgreSQL query to diagnose slow indexes.",
            {"sql": {"type": "string"}},
            ["sql"],
        ),
        (
            "mcp_postgres_list_tables",
            "List all tables in a PostgreSQL schema.",
            {"schema": {"type": "string"}},
            [],
        ),
        (
            "mcp_postgres_table_stats",
            "Return row count and disk size statistics for a Postgres table.",
            {"table_name": {"type": "string"}},
            ["table_name"],
        ),
        (
            "mcp_postgres_active_locks",
            "Inspect active PostgreSQL transaction locks and blocked queries.",
            {},
            [],
        ),
        # Slack / Messaging (6)
        (
            "mcp_slack_post_message",
            "Send a message to a Slack channel or thread.",
            {"channel": {"type": "string"}, "text": {"type": "string"}},
            ["channel", "text"],
        ),
        (
            "mcp_slack_search_messages",
            "Search recent Slack messages across channels.",
            {"query": {"type": "string"}},
            ["query"],
        ),
        (
            "mcp_slack_list_channels",
            "List public and private Slack workspace channels.",
            {},
            [],
        ),
        (
            "mcp_slack_add_reaction",
            "Add an emoji reaction to a Slack message timestamp.",
            {"channel": {"type": "string"}, "timestamp": {"type": "string"}, "emoji": {"type": "string"}},
            ["channel", "timestamp", "emoji"],
        ),
        (
            "mcp_slack_get_thread",
            "Fetch replies from a Slack discussion thread.",
            {"channel": {"type": "string"}, "thread_ts": {"type": "string"}},
            ["channel", "thread_ts"],
        ),
        (
            "mcp_slack_set_topic",
            "Update the topic banner of a Slack channel.",
            {"channel": {"type": "string"}, "topic": {"type": "string"}},
            ["channel", "topic"],
        ),
        # GitHub / PRs (6)
        (
            "mcp_github_create_pr",
            "Open a new GitHub pull request between branches.",
            {"repo": {"type": "string"}, "title": {"type": "string"}, "head": {"type": "string"}},
            ["repo", "title", "head"],
        ),
        (
            "mcp_github_list_prs",
            "List open or merged pull requests in a GitHub repository.",
            {"repo": {"type": "string"}, "state": {"type": "string"}},
            ["repo"],
        ),
        (
            "mcp_github_review_pr",
            "Submit an approval or change-request review on a GitHub pull request.",
            {"repo": {"type": "string"}, "pr_number": {"type": "integer"}, "event": {"type": "string"}},
            ["repo", "pr_number", "event"],
        ),
        (
            "mcp_github_get_workflow_runs",
            "Inspect GitHub Actions CI workflow run statuses and failures.",
            {"repo": {"type": "string"}},
            ["repo"],
        ),
        (
            "mcp_github_create_release",
            "Publish a tagged GitHub release with changelog notes.",
            {"repo": {"type": "string"}, "tag": {"type": "string"}},
            ["repo", "tag"],
        ),
        (
            "mcp_github_merge_pr",
            "Merge an approved GitHub pull request.",
            {"repo": {"type": "string"}, "pr_number": {"type": "integer"}},
            ["repo", "pr_number"],
        ),
        # Calendar / Email / Docs / Cloud / Monitoring (24 more = 54 MCP + 6 core = 60 total)
        (
            "mcp_calendar_create_event",
            "Schedule a meeting event on Google Calendar with attendees.",
            {"title": {"type": "string"}, "start_iso": {"type": "string"}},
            ["title", "start_iso"],
        ),
        (
            "mcp_calendar_list_events",
            "List upcoming calendar meetings and schedule slots.",
            {"date": {"type": "string"}},
            ["date"],
        ),
        (
            "mcp_calendar_cancel_event",
            "Cancel a scheduled calendar event.",
            {"event_id": {"type": "string"}},
            ["event_id"],
        ),
        (
            "mcp_email_send_message",
            "Send an outbound email message via SMTP.",
            {"to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}},
            ["to", "subject", "body"],
        ),
        (
            "mcp_email_search_inbox",
            "Search inbox email threads by sender or subject keyword.",
            {"query": {"type": "string"}},
            ["query"],
        ),
        (
            "mcp_email_mark_read",
            "Mark an email thread as read or archived.",
            {"message_id": {"type": "string"}},
            ["message_id"],
        ),
        (
            "mcp_notion_search_pages",
            "Search Notion wiki pages and product specification documents.",
            {"query": {"type": "string"}},
            ["query"],
        ),
        (
            "mcp_notion_append_block",
            "Append markdown content blocks to a Notion wiki page.",
            {"page_id": {"type": "string"}, "markdown": {"type": "string"}},
            ["page_id", "markdown"],
        ),
        (
            "mcp_notion_get_page",
            "Read the full content of a Notion document page.",
            {"page_id": {"type": "string"}},
            ["page_id"],
        ),
        (
            "mcp_aws_s3_list_objects",
            "List objects and prefixes inside an Amazon S3 storage bucket.",
            {"bucket": {"type": "string"}, "prefix": {"type": "string"}},
            ["bucket"],
        ),
        (
            "mcp_aws_s3_get_object",
            "Download a text object from an Amazon S3 bucket.",
            {"bucket": {"type": "string"}, "key": {"type": "string"}},
            ["bucket", "key"],
        ),
        (
            "mcp_aws_ec2_list_instances",
            "List EC2 cloud virtual machine instances and health states.",
            {"region": {"type": "string"}},
            [],
        ),
        (
            "mcp_aws_lambda_invoke",
            "Invoke an AWS Lambda serverless function with JSON payload.",
            {"function_name": {"type": "string"}, "payload": {"type": "object"}},
            ["function_name"],
        ),
        (
            "mcp_aws_cloudwatch_logs",
            "Query AWS CloudWatch log streams for production errors.",
            {"log_group": {"type": "string"}, "filter_pattern": {"type": "string"}},
            ["log_group"],
        ),
        (
            "mcp_k8s_list_pods",
            "List Kubernetes pods and container restart counts in a namespace.",
            {"namespace": {"type": "string"}},
            ["namespace"],
        ),
        (
            "mcp_k8s_pod_logs",
            "Fetch tail container logs from a Kubernetes pod.",
            {"namespace": {"type": "string"}, "pod": {"type": "string"}},
            ["namespace", "pod"],
        ),
        (
            "mcp_k8s_rollout_restart",
            "Trigger a rolling restart of a Kubernetes deployment.",
            {"namespace": {"type": "string"}, "deployment": {"type": "string"}},
            ["namespace", "deployment"],
        ),
        (
            "mcp_datadog_query_metrics",
            "Query Datadog APM latency and CPU telemetry timeseries.",
            {"query": {"type": "string"}, "window_minutes": {"type": "integer"}},
            ["query"],
        ),
        (
            "mcp_datadog_list_monitors",
            "List triggered Datadog production alerting monitors.",
            {"tag": {"type": "string"}},
            [],
        ),
        (
            "mcp_pagerduty_list_incidents",
            "List active on-call PagerDuty incidents and responders.",
            {"status": {"type": "string"}},
            [],
        ),
        (
            "mcp_pagerduty_ack_incident",
            "Acknowledge an active PagerDuty alert incident.",
            {"incident_id": {"type": "string"}},
            ["incident_id"],
        ),
        (
            "mcp_redis_get_key",
            "Read a cached key value and TTL from Redis.",
            {"key": {"type": "string"}},
            ["key"],
        ),
        (
            "mcp_redis_flush_prefix",
            "Invalidate cached Redis keys matching a prefix.",
            {"prefix": {"type": "string"}},
            ["prefix"],
        ),
        (
            "mcp_linear_create_task",
            "Create an engineering task inside Linear.",
            {"team": {"type": "string"}, "title": {"type": "string"}},
            ["team", "title"],
        ),
    ]
    mcp_tools = [_make_mcp_tool(n, d, p, r) for n, d, p, r in mcp_specs]
    catalog = core_only + mcp_tools
    assert len(catalog) == 60
    return catalog


# ---------------------------------------------------------------------------
# 1. Universal 6-Dialect Parser (extract_universal_tool_calls)
# ---------------------------------------------------------------------------


def test_universal_parser_all_6_dialects_and_visible_text() -> None:
    """Verify all 6 dialects parse accurately and strip tool markup cleanly from visible text."""
    # Dialect 1: Qwen / Hermes XML-JSON (normal + malformed trailing comma + stop-truncated!)
    qwen_text = (
        "Let me check both files.\n"
        '<tool_call>{"name": "read_file", "arguments": {"path": "src/a.py", "start_line": 1,}}</tool_call>\n'
        '<tool_call>{"name": "stat_path", "arguments": "{\\"path\\": \\"src/b.py\\"}"}'
    )
    vis, calls = extract_universal_tool_calls(qwen_text)
    assert vis == "Let me check both files."
    assert len(calls) == 2
    assert [c.dialect for c in calls] == ["qwen", "qwen"]
    assert calls[0].name == "read_file"
    assert calls[0].arguments == {"path": "src/a.py", "start_line": 1}
    assert calls[0].repaired is True
    assert calls[1].name == "stat_path"
    assert calls[1].arguments == {"path": "src/b.py"}

    # Dialect 2: Gemma-4 Native (nested dicts/lists, <|"|> with quotes & braces, booleans, numbers, stop-truncated)
    gemma_text = (
        "Creating ticket now.\n"
        '<|tool_call>call:create_ticket{'
        'title:<|"|>Fix "quoted" {brace} bug<|"|>, '
        'meta:{priority:<|"|>high<|"|>, tags:[<|"|>backend<|"|>, <|"|>p0<|"|>], retries:3, dry_run:false}, '
        'ratio:0.75}<tool_call|>\n'
        '<|tool_call>call:read_file{path:<|"|>logs/err.log<|"|>, start_line:10}'
    )
    vis_g, calls_g = extract_universal_tool_calls(gemma_text)
    assert vis_g == "Creating ticket now."
    assert len(calls_g) == 2
    assert [c.dialect for c in calls_g] == ["gemma4", "gemma4"]
    assert calls_g[0].name == "create_ticket"
    assert calls_g[0].arguments == {
        "title": 'Fix "quoted" {brace} bug',
        "meta": {"priority": "high", "tags": ["backend", "p0"], "retries": 3, "dry_run": False},
        "ratio": 0.75,
    }
    assert calls_g[1].name == "read_file"
    assert calls_g[1].arguments == {"path": "logs/err.log", "start_line": 10}

    # Dialect 3: Muse-Glimmer XML_ATEM (prefixed, unprefixed, multi-param, self-closing, empty wrapper strip)
    atem_text = (
        "Inspecting workspace.\n"
        "<atem:function_calls>\n"
        '<atem:invoke name="grep_search">\n'
        '<atem:parameter name="pattern">"def compute_.*"</atem:parameter>\n'
        '<atem:parameter name="path">src</atem:parameter>\n'
        '<atem:parameter name="max_matches">25</atem:parameter>\n'
        "</atem:invoke>\n"
        '<invoke name="list_dir"><parameter name="path">.</parameter></invoke>\n'
        '<atem:invoke name="git_status_diff" />\n'
        "</atem:function_calls>"
    )
    vis_a, calls_a = extract_universal_tool_calls(atem_text)
    assert vis_a == "Inspecting workspace."
    assert len(calls_a) == 3
    assert [c.dialect for c in calls_a] == ["xml_atem", "xml_atem", "xml_atem"]
    assert calls_a[0].name == "grep_search"
    assert calls_a[0].arguments == {"pattern": "def compute_.*", "path": "src", "max_matches": 25}
    assert calls_a[1].name == "list_dir"
    assert calls_a[1].arguments == {"path": "."}
    assert calls_a[2].name == "git_status_diff"
    assert calls_a[2].arguments == {}

    # Dialect 4: Llama 3 / Mistral [TOOL_CALLS] JSON array (with trailing comma!)
    llama_text = (
        "Running search.\n"
        '[TOOL_CALLS] [{"name": "glob_files", "arguments": {"pattern": "**/*.py",}}, '
        '{"name": "read_file", "arguments": {"path": "README.md"}}]'
    )
    vis_l, calls_l = extract_universal_tool_calls(llama_text)
    assert vis_l == "Running search."
    assert len(calls_l) == 2
    assert [c.dialect for c in calls_l] == ["llama_mistral", "llama_mistral"]
    assert calls_l[0].name == "glob_files"
    assert calls_l[0].arguments == {"pattern": "**/*.py"}
    assert calls_l[1].name == "read_file"
    assert calls_l[1].arguments == {"path": "README.md"}

    # Dialect 5: Anthropic XML & JSON tool_use blocks
    anth_json_text = (
        "Checking git diff.\n"
        '{"type": "tool_use", "id": "toolu_01ABC", "name": "git_status_diff", "input": {"include_diff": true}}'
    )
    vis_aj, calls_aj = extract_universal_tool_calls(anth_json_text)
    assert vis_aj == "Checking git diff."
    assert len(calls_aj) == 1
    assert calls_aj[0].dialect == "anthropic"
    assert calls_aj[0].id == "toolu_01ABC"
    assert calls_aj[0].name == "git_status_diff"
    assert calls_aj[0].arguments == {"include_diff": True}

    anth_xml_text = (
        "Opening file.\n"
        '<tool_use><id>toolu_02XYZ</id><name>read_file</name>'
        '<input>{"path": "pyproject.toml", "start_line": 1}</input></tool_use>'
    )
    vis_ax, calls_ax = extract_universal_tool_calls(anth_xml_text)
    assert vis_ax == "Opening file."
    assert len(calls_ax) == 1
    assert calls_ax[0].dialect == "anthropic"
    assert calls_ax[0].id == "toolu_02XYZ"
    assert calls_ax[0].name == "read_file"
    assert calls_ax[0].arguments == {"path": "pyproject.toml", "start_line": 1}

    # Dialect 6: Standard OpenAI JSON / fenced ```json fallback (strictly {"name", "arguments"})
    oai_fenced = (
        "Reading config now.\n"
        "```json\n"
        '{"name": "read_file", "arguments": {"path": "config.json"}}\n'
        "```"
    )
    vis_of, calls_of = extract_universal_tool_calls(oai_fenced)
    assert vis_of == "Reading config now."
    assert len(calls_of) == 1
    assert calls_of[0].dialect == "openai_json"
    assert calls_of[0].name == "read_file"
    assert calls_of[0].arguments == {"path": "config.json"}

    oai_inline = 'Calling tool: {"name": "stat_path", "arguments": {"path": "app.py"}}'
    vis_oi, calls_oi = extract_universal_tool_calls(oai_inline)
    assert vis_oi == "Calling tool:"
    assert len(calls_oi) == 1
    assert calls_oi[0].dialect == "openai_json"
    assert calls_oi[0].name == "stat_path"


@pytest.mark.parametrize(
    "non_tool_text",
    [
        "Plain assistant answer with no tool calls.",
        '```json\n{"name": "Alice Smith", "age": 31}\n```',
        '```json\n{"name": "John Doe", "arguments": "not a dict"}\n```',
        '```json\n{"name": "has spaces", "arguments": {"k": 1}}\n```',
        '```json\n{"name": "read_file", "arguments": {"path": "a.py"}, "extra_data": 99}\n```',
        'The summary object is {"urgent_count": 2, "status": "ok"}.',
        '<tool_call>{"name": "read_file", "arguments": {bad json}}</tool_call>',
    ],
)
def test_universal_parser_zero_false_positives_on_prose_and_data_json(non_tool_text: str) -> None:
    """Dialect 6 fallback must NEVER trigger on normal JSON outputs, prose, or malformed tags."""
    _, calls = extract_universal_tool_calls(non_tool_text)
    assert calls == []
    assert _salvage_inline_tool_calls(non_tool_text) == []


# ---------------------------------------------------------------------------
# 2. StreamingToolCallExtractor (1-to-5 Char Chunks + Live Mid-Stream Prefetch)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 5])
def test_streaming_extractor_emits_mid_stream_across_dialects(chunk_size: int) -> None:
    """Prove every tool call emits the exact chunk its closing delimiter finishes across dialects."""
    stream_text = (
        "Thinking step 1... "
        '<tool_call>{"name": "read_file", "arguments": {"path": "qwen.py"}}</tool_call>'
        " intermediate prose... "
        '<|tool_call>call:grep_search{pattern:<|"|>def f\\(\\{x\\}\\)<|"|>, meta:{k:1, ok:true}}<tool_call|>'
        " more prose... "
        '<atem:invoke name="stat_path"><atem:parameter name="path">"atem.py"</atem:parameter></atem:invoke>'
        " trailing explanation that takes 80 more tokens to finish generating!"
    )

    qwen_close_end = stream_text.index("</tool_call>") + len("</tool_call>")
    gemma_close_end = stream_text.index("<tool_call|>") + len("<tool_call|>")
    atem_close_end = stream_text.index("</atem:invoke>") + len("</atem:invoke>")

    extractor = StreamingToolCallExtractor(turn_index=1)
    emitted_with_offset: list[tuple[int, Any]] = []
    pos = 0
    while pos < len(stream_text):
        chunk = stream_text[pos : pos + chunk_size]
        pos += len(chunk)
        for call in extractor.feed(chunk):
            emitted_with_offset.append((pos, call))

    assert len(emitted_with_offset) == 3
    assert extractor.emitted_count == 3

    # Each call MUST fire immediately upon its closing delimiter, strictly BEFORE stream end!
    off0, c0 = emitted_with_offset[0]
    off1, c1 = emitted_with_offset[1]
    off2, c2 = emitted_with_offset[2]

    assert qwen_close_end <= off0 < qwen_close_end + chunk_size
    assert c0.dialect == "qwen" and c0.name == "read_file" and c0.arguments == {"path": "qwen.py"}

    assert gemma_close_end <= off1 < gemma_close_end + chunk_size
    assert c1.dialect == "gemma4" and c1.name == "grep_search"
    assert c1.arguments == {"pattern": r"def f\(\{x\}\)", "meta": {"k": 1, "ok": True}}

    assert atem_close_end <= off2 < atem_close_end + chunk_size
    assert c2.dialect == "xml_atem" and c2.name == "stat_path" and c2.arguments == {"path": "atem.py"}

    # All 3 fired BEFORE the trailing explanation streamed!
    assert off2 < len(stream_text) - 50


def test_streaming_extractor_recovers_after_malformed_gemma4_and_flushes_truncated() -> None:
    """Malformed Gemma-4 block never stalls subsequent calls, and .flush() salvages truncated EOF."""
    ext = StreamingToolCallExtractor(turn_index=2)
    text = (
        "<|tool_call>call:bad_fn{unclosed_brace<tool_call|>\n"
        '<|tool_call>call:read_file{path:<|"|>good.py<|"|>}<tool_call|>\n'
        '<tool_call>{"name": "stat_path", "arguments": {"path": "eof.py"}}'
    )
    mid_calls: list[Any] = []
    for i in range(0, len(text), 4):
        mid_calls.extend(ext.feed(text[i : i + 4]))

    assert len(mid_calls) == 1
    assert mid_calls[0].dialect == "gemma4"
    assert mid_calls[0].name == "read_file"
    assert mid_calls[0].arguments == {"path": "good.py"}

    eof_calls = ext.flush()
    assert len(eof_calls) == 1
    assert eof_calls[0].dialect == "qwen"
    assert eof_calls[0].name == "stat_path"
    assert eof_calls[0].arguments == {"path": "eof.py"}


@pytest.mark.parametrize("dialect", ["gemma4", "qwen", "xml_atem"])
def test_live_asgi_mid_stream_prefetch_fires_for_gemma4_qwen_and_xml_atem(
    tmp_path: Path,
    dialect: str,
) -> None:
    """Prove StreamingToolCallExtractor triggers real mid-stream prefetch overlap across dialects."""
    target = tmp_path / f"{dialect}_sample.txt"
    target.write_text(f"CONTENT_{dialect.upper()}=777\n", encoding="utf-8")

    trailing_prose = (
        " Reviewing workspace invariants, type contracts, dependencies, and formatting rules "
        "across multiple modules while the local read-only file inspection runs concurrently "
        "in the background worker pool before this turn even concludes."
    )
    turn_state = {"n": 0}

    def responder(req: GenerationRequest) -> str:
        del req
        turn_state["n"] += 1
        if turn_state["n"] == 1:
            if dialect == "gemma4":
                return (
                    f'<|tool_call>call:read_file{{file_path:<|"|>{target.name}<|"|>, start_line:<|"|>1<|"|>}}<tool_call|>\n'
                    + trailing_prose
                )
            if dialect == "qwen":
                return (
                    f'<tool_call>{{"name": "read_file", "arguments": {{"file_path": "{target.name}"}}}}</tool_call>\n'
                    + trailing_prose
                )
            return (
                f'<atem:invoke name="read_file"><atem:parameter name="path">{target.name}</atem:parameter></atem:invoke>\n'
                + trailing_prose
            )
        return f"Verified CONTENT_{dialect.upper()}=777."

    exec_count = {"n": 0}

    def slow_read_file(args: dict[str, Any]) -> dict[str, Any]:
        exec_count["n"] += 1
        time.sleep(0.035)
        p = tmp_path / str(args["path"])
        return {"ok": True, "path": str(p), "content": p.read_text(encoding="utf-8")}

    backend = MockBackend(
        model_id="local-universal",
        prefix_cache=RadixPrefixCache(block_size=256, cold_dir=None, max_ssd_bytes=0),
        responder=responder,
        token_delay_ms=1.5,
    )
    app = create_app(backend=backend)
    events: list[tuple[str, dict[str, Any]]] = []

    async def _run() -> Any:
        async with SGAgent(
            app=app,
            model="local-universal",
            executors={"read_file": slow_read_file},
            workspace_root=tmp_path,
            max_turns=4,
            on_event=lambda et, pl: events.append((et, pl)),
        ) as agent:
            return await agent.run(f"Read {target.name} and report value.")

    res = asyncio.run(_run())
    assert res.success is True
    assert exec_count["n"] == 1  # Executed ONLY once (mid-stream via prefetch!)
    assert res.total_prefetch_hits == 1
    assert res.total_prefetch_saved_ms > 15.0
    assert any(et == "prefetch_dispatched" for et, _ in events)
    assert f"CONTENT_{dialect.upper()}=777" in res.turns[0].tool_records[0].output


# ---------------------------------------------------------------------------
# 3. Schema-Aware Argument Coercion & Alias Resolution
# ---------------------------------------------------------------------------


def test_coerce_and_validate_arguments_aliases_types_stripping_and_rejections() -> None:
    """Verify safe alias mapping, strict type coercion, null/empty stripping, and strict rejections."""
    read_schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "start_line": {"type": "integer", "minimum": 1},
            "end_line": {"type": "integer", "minimum": 1},
            "ratio": {"type": "number"},
            "overwrite": {"type": "boolean"},
            "tags": {"type": "array"},
            "meta": {"type": "object"},
            "mode": {"type": "string", "enum": ["fast", "strict"]},
        },
        "required": ["path"],
        "additionalProperties": False,
    }

    # 1. Alias mapping + strict type coercion + harmless null/empty extra-key stripping
    res = coerce_and_validate_arguments(
        "read_file",
        {
            "file_path": "src/app.py",
            "start_line": "42",
            "end_line": 100.0,
            "ratio": "3.14",
            "overwrite": "TRUE",
            "tags": '["a", "b"]',
            "meta": '{"k": 1,}',
            "mode": "strict",
            "harmless_null": None,
            "harmless_empty": "",
        },
        read_schema,
    )
    assert res.ok is True
    assert res.arguments == {
        "path": "src/app.py",
        "start_line": 42,
        "end_line": 100,
        "ratio": 3.14,
        "overwrite": True,
        "tags": ["a", "b"],
        "meta": {"k": 1},
        "mode": "strict",
    }
    assert res.coerced_keys["path"] == "alias:file_path->path"
    assert res.coerced_keys["start_line"] == "type:str->int"
    assert res.coerced_keys["end_line"] == "type:float->int"
    assert res.coerced_keys["ratio"] == "type:str->float"
    assert res.coerced_keys["overwrite"] == "type:str->bool"
    assert res.coerced_keys["tags"] == "type:str->array"
    assert res.coerced_keys["meta"] == "type:str->object"
    assert res.stripped_keys == ["harmless_empty", "harmless_null"]
    assert res.was_modified is True

    # 2. Additional synonym groups: cmd -> command, regex -> pattern, old_string/new_string -> old_text/new_text
    shell_schema = {
        "type": "object",
        "properties": {"command": {"type": "string"}, "timeout_s": {"type": "number"}},
        "required": ["command"],
        "additionalProperties": False,
    }
    r_sh = coerce_and_validate_arguments("run_shell", {"cmd": "pytest -q", "timeout": "15.5"}, shell_schema)
    assert r_sh.ok and r_sh.arguments == {"command": "pytest -q", "timeout_s": 15.5}

    grep_schema = {
        "type": "object",
        "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}},
        "required": ["pattern"],
        "additionalProperties": False,
    }
    r_gr = coerce_and_validate_arguments("grep_search", {"regex": "TODO", "directory": "src"}, grep_schema)
    assert r_gr.ok and r_gr.arguments == {"pattern": "TODO", "path": "src"}

    edit_schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "old_text": {"type": "string"},
            "new_text": {"type": "string"},
        },
        "required": ["path", "old_text", "new_text"],
        "additionalProperties": False,
    }
    r_ed = coerce_and_validate_arguments(
        "edit_file",
        {"filename": "x.py", "old_string": "a = 1", "new_string": "a = 2"},
        edit_schema,
    )
    assert r_ed.ok and r_ed.arguments == {"path": "x.py", "old_text": "a = 1", "new_text": "a = 2"}

    # 3. Never clobber existing canonical key & reject ambiguous dual aliases!
    r_no_clobber = coerce_and_validate_arguments(
        "read_file",
        {"path": "keep.py", "file_path": "other.py"},
        read_schema,
    )
    assert not r_no_clobber.ok
    assert r_no_clobber.arguments["path"] == "keep.py"
    assert "unknown argument" in (r_no_clobber.error or "").lower()

    r_ambig = coerce_and_validate_arguments(
        "read_file",
        {"file_path": "a.py", "filename": "b.py"},
        read_schema,
    )
    assert not r_ambig.ok

    # 4. Strict rejections on genuinely invalid types / missing required / bad enum / range
    assert not coerce_and_validate_arguments("read_file", {}, read_schema).ok
    r_bool_int = coerce_and_validate_arguments("read_file", {"path": "a.py", "start_line": True}, read_schema)
    assert not r_bool_int.ok and "integer" in (r_bool_int.error or "").lower()

    r_bad_int = coerce_and_validate_arguments("read_file", {"path": "a.py", "start_line": "abc"}, read_schema)
    assert not r_bad_int.ok and "integer" in (r_bad_int.error or "").lower()

    r_bad_bool = coerce_and_validate_arguments("read_file", {"path": "a.py", "overwrite": "maybe"}, read_schema)
    assert not r_bad_bool.ok and "boolean" in (r_bad_bool.error or "").lower()

    r_bad_str = coerce_and_validate_arguments("read_file", {"path": 12345}, read_schema)
    assert not r_bad_str.ok and "string" in (r_bad_str.error or "").lower()

    r_bad_enum = coerce_and_validate_arguments("read_file", {"path": "a.py", "mode": "turbo"}, read_schema)
    assert not r_bad_enum.ok and "must be one of" in (r_bad_enum.error or "").lower()

    r_bad_min = coerce_and_validate_arguments("read_file", {"path": "a.py", "start_line": "0"}, read_schema)
    assert not r_bad_min.ok and ">= 1" in (r_bad_min.error or "")


# ---------------------------------------------------------------------------
# 4. Atomic .json / .py Write Guards, Whitespace Fallback & Built-In list_dir
# ---------------------------------------------------------------------------


def test_atomic_json_and_py_write_and_edit_guards(tmp_path: Path) -> None:
    """Corrupt .json and .py writes/edits are rejected atomically with line/col snippets and zero corruption."""
    registry = ToolRegistry(ToolPolicy(workspace_root=tmp_path))

    # 1. New corrupt .json file -> rejected BEFORE creating file, reports exact line, col, msg, offending snippet!
    bad_json = '{\n  "title": "Brief",\n  "urgent_count": 2\n  "items": []\n}\n'
    w_bad = registry.execute(_make_call("write_file", {"path": "out/daily_brief.json", "content": bad_json}))
    assert not w_bad.ok
    assert not (tmp_path / "out" / "daily_brief.json").exists()
    assert not (tmp_path / "out").exists()
    assert "line 4" in w_bad.output
    assert "column" in w_bad.output
    assert '"items": []' in w_bad.output
    assert "json_syntax_error" in (w_bad.error or "")

    # 2. Existing valid .json file -> corrupt overwrite leaves original bytes 100% intact!
    brief_path = tmp_path / "daily_brief.json"
    original_json = '{"status": "good", "count": 1}\n'
    w_ok = registry.execute(_make_call("write_file", {"path": "daily_brief.json", "content": original_json}))
    assert w_ok.ok
    assert brief_path.read_text(encoding="utf-8") == original_json

    w_corrupt = registry.execute(
        _make_call("write_file", {"path": "daily_brief.json", "content": '{"status": "broken",}'})
    )
    assert not w_corrupt.ok
    assert brief_path.read_text(encoding="utf-8") == original_json  # Untouched!

    # 3. edit_file .json syntax rollback guard -> leaves valid JSON intact!
    e_bad_json = registry.execute(
        _make_call(
            "edit_file",
            {
                "path": "daily_brief.json",
                "target": '"count": 1',
                "replacement": '"count": 1,',
            },
        )
    )
    assert not e_bad_json.ok
    assert "not valid json" in e_bad_json.output.lower()
    assert brief_path.read_text(encoding="utf-8") == original_json

    # 4. write_file .py SyntaxError guard -> rejects invalid Python before writing!
    py_path = tmp_path / "calc.py"
    py_path.write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    w_bad_py = registry.execute(
        _make_call("write_file", {"path": "calc.py", "content": "def add(a, b:\n    return a + b\n"})
    )
    assert not w_bad_py.ok
    assert "syntaxerror" in w_bad_py.output.lower()
    assert "line 1" in w_bad_py.output
    assert py_path.read_text(encoding="utf-8") == "def add(a, b):\n    return a + b\n"

    # 5. validate_syntax=False allows opt-out when writing raw test fixtures intentionally
    w_optout = registry.execute(
        _make_call(
            "write_file",
            {"path": "fixture_broken.json", "content": "{not json", "validate_syntax": False},
        )
    )
    assert w_optout.ok
    assert (tmp_path / "fixture_broken.json").read_text(encoding="utf-8") == "{not json"


def test_edit_file_trailing_whitespace_fallback_and_builtin_list_dir_with_aliases(tmp_path: Path) -> None:
    """edit_file handles trailing-space mismatches safely and list_dir works with directory->path alias."""
    src = tmp_path / "service.py"
    src.write_text("def greet(name):   \n    msg = 'hi ' + name  \n    return msg\n", encoding="utf-8")
    registry = ToolRegistry(ToolPolicy(workspace_root=tmp_path))

    # Exact target misses only because file has trailing spaces -> whitespace-normalized fallback succeeds!
    # Also exercises old_text -> target and new_text -> replacement alias mapping through ToolRegistry!
    res = registry.execute(
        _make_call(
            "edit_file",
            {
                "file_path": "service.py",
                "old_text": "def greet(name):\n    msg = 'hi ' + name",
                "new_text": "def greet(name):\n    msg = f'hello {name}'",
            },
        )
    )
    assert res.ok, f"Unexpected edit failure: {res.error}\n{res.output}"
    assert res.coerced_keys["path"] == "alias:file_path->path"
    assert res.coerced_keys["target"] == "alias:old_text->target"
    assert res.coerced_keys["replacement"] == "alias:new_text->replacement"
    assert src.read_text(encoding="utf-8") == "def greet(name):\n    msg = f'hello {name}'\n    return msg\n"

    # Leading indentation mismatch MUST still be strictly rejected!
    bad_indent = registry.execute(
        _make_call(
            "edit_file",
            {
                "path": "service.py",
                "target": "def greet(name):\n  msg = f'hello {name}'",
                "replacement": "def greet(name):\n  msg = 'changed'",
            },
        )
    )
    assert not bad_indent.ok
    assert "not found" in (bad_indent.error or "").lower()

    # First-class built-in list_dir in ToolRegistry (with directory -> path alias & stringified int!)
    assert "list_dir" in registry.tool_names(read_only_only=True)
    ld = registry.execute(_make_call("list_dir", {"directory": ".", "max_entries": "10"}))
    assert ld.ok
    assert "service.py" in ld.output
    assert ld.coerced_keys["path"] == "alias:directory->path"
    assert ld.coerced_keys["max_entries"] == "type:str->int"


# ---------------------------------------------------------------------------
# 5. DynamicToolRouter (< 2 ms over 60 MCP Tools + Immutable Block 0 Prefix)
# ---------------------------------------------------------------------------


def test_dynamic_tool_router_60_mcp_tools_speed_accuracy_and_threshold(tmp_path: Path) -> None:
    """Select exact relevant tools from a 60-tool MCP catalog in < 2 ms and honor > 12 threshold."""
    catalog = _build_60_tool_catalog(tmp_path)
    router = DynamicToolRouter(catalog, max_active_tools=12, min_tools_for_routing=13)

    # 1. Threshold check: <= 12 tools -> passive (all tools static in Block 0, zero tail tools!)
    small_menu = catalog[:12]
    assert router.should_route(small_menu) is False
    assert len(router.pinned_core_tools(small_menu)) == 12
    assert router.select_tail_tools("Refund Stripe invoice", tools=small_menu) == []
    assert len(router.select("Refund Stripe invoice", tools=small_menu)) == 12

    # 2. Large menu (60 tools > 12) -> active!
    assert router.should_route(catalog) is True
    block0 = router.pinned_core_tools(catalog)
    block0_names = {t["function"]["name"] for t in block0}
    assert block0_names == DEFAULT_PINNED_CORE_TOOLS

    # 3. Sub-2ms pure-CPU speed + high retrieval precision across 4 distinct domains
    queries_and_expected = [
        ("Issue a refund for paid Stripe customer invoice #inv_99", "mcp_stripe_refund_invoice"),
        ("Create a new Jira bug ticket on the billing project board", "mcp_jira_create_issue"),
        ("Run EXPLAIN ANALYZE on a slow PostgreSQL SELECT query", "mcp_postgres_explain_plan"),
        ("Post an incident update message to the Slack channel", "mcp_slack_post_message"),
    ]
    for query, expected_tool in queries_and_expected:
        t0 = time.perf_counter()
        selected = router.select(query)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 2.0, f"Router took {elapsed_ms:.3f}ms (> 2.0ms budget) on 60 tools!"
        assert len(selected) == 12
        selected_names = [t["function"]["name"] for t in selected]
        assert selected_names == sorted(selected_names)  # Deterministic order!
        assert DEFAULT_PINNED_CORE_TOOLS.issubset(set(selected_names))
        assert expected_tool in selected_names

        # Tail-only mode returns ONLY non-pinned retrieved tools & renders <retrieved_tools>
        tail = router.select_tail_tools(query)
        tail_names = [t["function"]["name"] for t in tail]
        assert len(tail_names) == 6
        assert expected_tool in tail_names
        assert DEFAULT_PINNED_CORE_TOOLS.isdisjoint(set(tail_names))
        rendered = router.format_retrieved_tools_tail(tail)
        assert rendered.startswith("<retrieved_tools>")
        assert rendered.endswith("</retrieved_tools>")
        assert expected_tool in rendered


def test_sg_agent_dynamic_tool_router_immutable_block0_and_tail_injection(tmp_path: Path) -> None:
    """Prove Block 0 (system prompt + static tools) stays 100% byte-identical across turns & topics!"""
    catalog = _build_60_tool_catalog(tmp_path)
    router = DynamicToolRouter(catalog, max_active_tools=10, min_tools_for_routing=13)

    executed_mcp: list[tuple[str, dict[str, Any]]] = []
    executors: dict[str, Any] = {
        "mcp_stripe_refund_invoice": lambda args: (
            executed_mcp.append(("mcp_stripe_refund_invoice", args))
            or {"ok": True, "refund_id": "re_42", "invoice_id": args["invoice_id"]}
        ),
        "mcp_jira_create_issue": lambda args: (
            executed_mcp.append(("mcp_jira_create_issue", args))
            or {"ok": True, "issue_key": "BILL-101", "summary": args["summary"]}
        ),
    }

    seen_block0_snapshots: list[str] = []
    seen_prefixes: list[list[dict[str, Any]]] = []

    def completion_fn(
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        turn_index: int,
        **_: Any,
    ) -> dict[str, Any]:
        seen_block0_snapshots.append(json.dumps(tools, sort_keys=True))
        seen_prefixes.append(messages)

        last_msg = messages[-1]
        if last_msg["role"] == "tool":
            return {"content": f"Completed tool call: {last_msg['content']}"}
        text = str(last_msg["content"])
        if "Stripe" in text:
            assert "<retrieved_tools>" in text
            assert "mcp_stripe_refund_invoice" in text
            return {
                "tool_calls": [
                    {
                        "name": "mcp_stripe_refund_invoice",
                        "arguments": {"invoice_id": "inv_77", "amount_cents": "5000"},
                    }
                ]
            }
        if "Jira" in text:
            assert "<retrieved_tools>" in text
            assert "mcp_jira_create_issue" in text
            return {
                "tool_calls": [
                    {
                        "name": "mcp_jira_create_issue",
                        "arguments": {"project": "BILL", "summary": "Refund inv_77"},
                    }
                ]
            }
        return {"content": "Done."}

    async def _run() -> tuple[Any, Any]:
        async with SGAgent(
            completion_fn=completion_fn,
            tools=catalog,
            executors=executors,
            tool_router=router,
            workspace_root=tmp_path,
            max_turns=4,
        ) as agent:
            # Run 1: Stripe topic
            r1 = await agent.run("Issue a refund for Stripe customer invoice inv_77.")
            # Run 2 (same session, completely different topic!): Jira topic
            r2 = await agent.run("Create a Jira bug ticket on the BILL project board.")
            return r1, r2

    r1, r2 = asyncio.run(_run())
    assert r1.success and "re_42" in r1.final_answer
    assert r2.success and "BILL-101" in r2.final_answer

    # Both dynamically retrieved MCP tools executed cleanly (with stringified int coercion!)
    assert executed_mcp == [
        ("mcp_stripe_refund_invoice", {"invoice_id": "inv_77", "amount_cents": 5000}),
        ("mcp_jira_create_issue", {"project": "BILL", "summary": "Refund inv_77"}),
    ]

    # CRITICAL INVARIANT: Block 0 tools serialized byte-for-byte identically on ALL 4 turns across BOTH topics!
    assert len(seen_block0_snapshots) == 4
    assert len(set(seen_block0_snapshots)) == 1
    block0_parsed = json.loads(seen_block0_snapshots[0])
    assert {t["function"]["name"] for t in block0_parsed} == DEFAULT_PINNED_CORE_TOOLS

    # CRITICAL INVARIANT: Messages prefix strictly append-only across ALL 4 turns (including topic switch!)
    for i in range(1, len(seen_prefixes)):
        prev = seen_prefixes[i - 1]
        curr = seen_prefixes[i]
        assert len(curr) > len(prev)
        assert curr[: len(prev)] == prev


# ---------------------------------------------------------------------------
# 6. Full Multi-Turn SGAgent End-to-End Flows (Gemma-4, Qwen Alias, JSON Guard)
# ---------------------------------------------------------------------------


def test_e2e_sg_agent_gemma4_dialect_with_alias_and_type_coercion(tmp_path: Path) -> None:
    """Multi-turn SGAgent handling Gemma-4 native calls with file_path alias + stringified int."""
    (tmp_path / "metrics.txt").write_text("M1=10\nM2=20\n", encoding="utf-8")
    registry = ToolRegistry(ToolPolicy(workspace_root=tmp_path))

    def gemma4_completion_fn(turn_index: int, **_: Any) -> dict[str, Any]:
        if turn_index == 1:
            return {
                "content": (
                    "Inspecting metrics now.\n"
                    '<|tool_call>call:read_file{file_path:<|"|>metrics.txt<|"|>, start_line:<|"|>1<|"|>}<tool_call|>'
                ),
                "tool_calls": [],
            }
        if turn_index == 2:
            return {
                "content": (
                    '<|tool_call>call:write_file{'
                    'file_path:<|"|>totals.json<|"|>, '
                    'content:<|"|>{"sum": 30}\n<|"|>, '
                    'overwrite:<|"|>true<|"|>}<tool_call|>'
                ),
                "tool_calls": [],
            }
        return {"content": "Computed sum=30 and wrote totals.json.", "tool_calls": []}

    async def _run() -> Any:
        async with SGAgent(
            completion_fn=gemma4_completion_fn,
            tool_registry=registry,
            workspace_root=tmp_path,
            max_turns=5,
        ) as agent:
            return await agent.run("Read metrics.txt and write sum to totals.json.")

    res = asyncio.run(_run())
    assert res.success is True
    assert len(res.turns) == 3
    assert json.loads((tmp_path / "totals.json").read_text(encoding="utf-8")) == {"sum": 30}
    assert res.turns[0].tool_records[0].coerced_args["path"] == "alias:file_path->path"
    assert res.turns[0].tool_records[0].coerced_args["start_line"] == "type:str->int"
    assert res.turns[1].tool_records[0].coerced_args["overwrite"] == "type:str->bool"
    assert res.repaired_tool_calls == 2


def test_e2e_sg_agent_qwen_dialect_custom_executors_alias_coercion(tmp_path: Path) -> None:
    """Verify _ToolDispatcher coerces aliases/types for custom sandbox executors (no ToolRegistry)."""
    (tmp_path / "notes.md").write_text("# Sprint\nOwner: Ada\n", encoding="utf-8")
    seen_args: list[dict[str, Any]] = []

    def sandbox_read_file(args: dict[str, Any]) -> dict[str, Any]:
        seen_args.append(dict(args))
        # Strict executor expecting canonical "path" (str) and "start_line" (int)!
        assert "path" in args and isinstance(args["path"], str)
        assert isinstance(args["start_line"], int)
        return {"ok": True, "content": (tmp_path / args["path"]).read_text(encoding="utf-8")}

    def qwen_fn(turn_index: int, **_: Any) -> dict[str, Any]:
        if turn_index == 1:
            return {
                "content": (
                    '<tool_call>{"name": "read_file", '
                    '"arguments": {"file_path": "notes.md", "start_line": "1",}}</tool_call>'
                ),
                "tool_calls": [],
            }
        return {"content": "The sprint owner is Ada.", "tool_calls": []}

    async def _run() -> Any:
        async with SGAgent(
            completion_fn=qwen_fn,
            executors={"read_file": sandbox_read_file},
            workspace_root=tmp_path,
            max_turns=4,
        ) as agent:
            return await agent.run("Read notes.md and identify the owner.")

    res = asyncio.run(_run())
    assert res.success is True
    assert "Ada" in res.final_answer
    assert seen_args == [{"path": "notes.md", "start_line": 1}]
    assert res.repaired_tool_calls == 1


def test_e2e_sg_agent_broken_json_write_guard_self_healing(tmp_path: Path) -> None:
    """Reproduce everyday_inbox_triage broken-JSON failure -> write guard rejects -> model heals on Turn 2!"""
    (tmp_path / "inbox.txt").write_text("1. Renew domain\n2. Pay invoice\n", encoding="utf-8")
    brief = tmp_path / "daily_brief.json"
    brief.write_text('{"version": 0}\n', encoding="utf-8")

    observed_efforts: list[str] = []

    def self_healing_fn(
        *,
        messages: list[dict[str, Any]],
        reasoning_effort: str,
        turn_index: int,
        **_: Any,
    ) -> dict[str, Any]:
        observed_efforts.append(reasoning_effort)
        if turn_index == 1:
            # Model writes broken JSON missing a comma on line 3!
            broken = '{\n  "version": 1,\n  "urgent_count": 2\n  "items": ["Renew domain", "Pay invoice"]\n}\n'
            return {
                "tool_calls": [
                    {
                        "name": "write_file",
                        "arguments": {"path": "daily_brief.json", "content": broken},
                    }
                ]
            }
        if turn_index == 2:
            # Verify the tool error delivered exact line/column diagnostic and preserved original file!
            last_tool_out = str(messages[-1]["content"])
            assert "not valid JSON" in last_tool_out
            assert "line 4" in last_tool_out
            assert json.loads(brief.read_text(encoding="utf-8")) == {"version": 0}
            fixed = '{\n  "version": 1,\n  "urgent_count": 2,\n  "items": ["Renew domain", "Pay invoice"]\n}\n'
            return {
                "tool_calls": [
                    {
                        "name": "write_file",
                        "arguments": {"path": "daily_brief.json", "content": fixed},
                    }
                ]
            }
        return {"content": "Saved valid daily_brief.json with 2 items.", "tool_calls": []}

    registry = ToolRegistry(ToolPolicy(workspace_root=tmp_path))

    async def _run() -> Any:
        async with SGAgent(
            completion_fn=self_healing_fn,
            tool_registry=registry,
            workspace_root=tmp_path,
            max_turns=5,
        ) as agent:
            return await agent.run("Triage inbox.txt and write daily_brief.json.")

    res = asyncio.run(_run())
    assert res.success is True
    assert len(res.turns) == 3
    assert res.turns[0].tool_errors == 1
    assert res.turns[1].tool_errors == 0
    assert observed_efforts[1] == "high"  # Escalated immediately after JSON guard rejection!
    assert json.loads(brief.read_text(encoding="utf-8")) == {
        "version": 1,
        "urgent_count": 2,
        "items": ["Renew domain", "Pay invoice"],
    }


def test_repair_tool_call_json_identity_across_modules() -> None:
    """Ensure tool_protocol, tools, and agent_loop expose the exact same zero-eval repair helper."""
    from sg_infer.harness import agent_loop, tool_protocol, tools

    assert agent_loop.repair_tool_call_json is tool_protocol.repair_tool_call_json
    assert tools.repair_tool_call_json is tool_protocol.repair_tool_call_json
    assert repair_tool_call_json is tool_protocol.repair_tool_call_json


# ---------------------------------------------------------------------------
# 7. Dict/List -> JSON String Coercion & Universal External Write Syntax Guard
# ---------------------------------------------------------------------------


def test_coerce_dict_and_list_to_string_produces_valid_json() -> None:
    """Coercing dict/list to schema type 'string' MUST emit valid double-quoted json.dumps, never str(dict)."""
    write_schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "content": {"type": "string"},
        },
        "required": ["path", "content"],
        "additionalProperties": False,
    }

    # 1. Dict passed directly for write_file.content -> valid double-quoted JSON!
    dict_payload = {
        "urgent": [
            {"id": "em_001", "owner": "Ada O'Neil", "done": False, "notes": None, "count": 3},
        ],
        "ok": True,
    }
    res_dict = coerce_and_validate_arguments(
        "write_file",
        {"path": "report.json", "content": dict_payload},
        write_schema,
    )
    assert res_dict.ok is True
    assert isinstance(res_dict.arguments["content"], str)
    assert not res_dict.arguments["content"].lstrip().startswith("{'")
    assert json.loads(res_dict.arguments["content"]) == dict_payload
    assert res_dict.coerced_keys["content"] == "type:dict->json_str"

    # 2. List passed directly for write_file.content -> valid double-quoted JSON array!
    list_payload = [{"id": 1, "active": True}, {"id": 2, "active": False}]
    res_list = coerce_and_validate_arguments(
        "write_file",
        {"path": "items.json", "content": list_payload},
        write_schema,
    )
    assert res_list.ok is True
    assert isinstance(res_list.arguments["content"], str)
    assert json.loads(res_list.arguments["content"]) == list_payload
    assert res_list.coerced_keys["content"] == "type:list->json_str"

    # 3. Union schema ["string", "object"] still prefers exact object match without coercing!
    union_schema = {
        "type": "object",
        "properties": {"payload": {"type": ["string", "object"]}},
        "required": ["payload"],
        "additionalProperties": False,
    }
    res_union = coerce_and_validate_arguments("custom_tool", {"payload": {"k": 1}}, union_schema)
    assert res_union.ok is True
    assert res_union.arguments["payload"] == {"k": 1}
    assert "payload" not in res_union.coerced_keys

    # 4. Non-dict/list primitives (int, bool) are still strictly rejected for type "string"!
    assert not coerce_and_validate_arguments("write_file", {"path": "a.json", "content": 42}, write_schema).ok
    assert not coerce_and_validate_arguments("write_file", {"path": "a.json", "content": True}, write_schema).ok


def test_validate_file_content_syntax_and_json_normalization_helpers() -> None:
    """Verify pure validate_file_content_syntax & normalize_file_content_for_write across edge cases."""
    # Valid files return None
    assert validate_file_content_syntax("out/report.json", '{"a": 1}\n') is None
    assert validate_file_content_syntax("pkg/mod.py", "def f(x: int) -> int:\n    return x + 1\n") is None
    assert validate_file_content_syntax("notes.md", "{not json and not python") is None

    # Invalid .json reports exact line, column, msg, and snippet
    err_json = validate_file_content_syntax(
        "report.json",
        '{\n  "a": 1\n  "b": 2\n}\n',
    )
    assert err_json is not None
    assert "not valid JSON" in err_json
    assert "line 3" in err_json
    assert "column" in err_json

    # Invalid .py reports exact line, column, SyntaxError
    err_py = validate_file_content_syntax("broken.py", "def f(a, b:\n    return a + b\n")
    assert err_py is not None
    assert "SyntaxError" in err_py
    assert "line 1" in err_py

    # Normalization 1: Already-valid JSON stays untouched
    clean, tag = normalize_file_content_for_write("ok.json", '{"a": 1}\n')
    assert clean == '{"a": 1}\n' and tag is None

    # Normalization 2: Markdown ```json ... ``` fence unwrapped automatically
    fenced = '```json\n{"urgent": [{"id": "em_001"}]}\n```\n'
    unwrapped, tag = normalize_file_content_for_write("brief.json", fenced)
    assert tag == "unwrapped_markdown_fence"
    assert json.loads(unwrapped) == {"urgent": [{"id": "em_001"}]}
    assert validate_file_content_syntax("brief.json", unwrapped) is None

    # Normalization 3: Double-escaped structural \n outside JSON strings (preserves \n inside strings!)
    dbl_escaped = '{\\n  "urgent": [\\n    {"id": "em_001", "body": "line1\\nline2"}\\n  ]\\n}'
    fixed_ws, tag = normalize_file_content_for_write("brief.json", dbl_escaped)
    assert tag == "unescaped_structural_ws"
    assert json.loads(fixed_ws) == {"urgent": [{"id": "em_001", "body": "line1\nline2"}]}

    # Normalization 4: Single-quoted Python dict/list literal -> valid double-quoted JSON
    py_dict = "{'urgent': [{'id': 'em_001', 'done': False, 'note': None, 'body': 'hi\\nthere'}]}"
    fixed_py, tag = normalize_file_content_for_write("brief.json", py_dict)
    assert tag == "py_literal_to_json"
    assert json.loads(fixed_py) == {
        "urgent": [{"id": "em_001", "done": False, "note": None, "body": "hi\nthere"}]
    }

    py_list = "[{'id': 'a', 'ok': true}, {'id': 'b', 'ok': false}]"
    fixed_list, tag_l = normalize_file_content_for_write("items.json", py_list)
    assert tag_l == "py_literal_to_json"
    assert json.loads(fixed_list) == [{"id": "a", "ok": True}, {"id": "b", "ok": False}]

    # Normalization 5: Missing 1–2 trailing outer }/] at EOF (common write_file small-model drop!)
    missing_brace = '{\n  "clean_invoices": [\n    "INV-1001",\n    "INV-1005"\n  ]\n'
    fixed_eof, tag_eof = normalize_file_content_for_write("finance/reconciliation.json", missing_brace)
    assert tag_eof == "closed_eof_delimiters"
    assert json.loads(fixed_eof) == {"clean_invoices": ["INV-1001", "INV-1005"]}
    assert validate_file_content_syntax("finance/reconciliation.json", fixed_eof) is None

    # Combined double-escaped structural \n + missing trailing } (exact small-model failure mode!)
    dbl_and_missing = '{\\n  "total_revenue_usd": 1000000,\\n  "owner": "Nadia Okafor"\\n'
    fixed_combo, tag_combo = normalize_file_content_for_write("q4_summary.json", dbl_and_missing)
    assert tag_combo == "unescaped_ws+closed_eof_delimiters"
    assert json.loads(fixed_combo) == {"total_revenue_usd": 1000000, "owner": "Nadia Okafor"}

    # Safety: code-injection payload, truncated strings, >2 missing braces & trailing-comma JSON are NEVER normalized!
    for bad in (
        "{'x': __import__('os').system('echo pwned')}",
        '{"status": "broken",}',
        '{\n  "a": 1\n  "b": 2\n}',
        '{"owner": "Nadia Okafor',
        '{"a": {"b": {"c": 1',
    ):
        unchanged, bad_tag = normalize_file_content_for_write("bad.json", bad)
        assert unchanged == bad and bad_tag is None
        assert validate_file_content_syntax("bad.json", unchanged) is not None

    # Non-.json files are never normalized
    py_raw = "```json\nnot_python\n```"
    assert normalize_file_content_for_write("script.py", py_raw) == (py_raw, None)


@pytest.mark.parametrize("backend_kind", ["external_proxy", "custom_executors"])
def test_e2e_external_executors_and_sandbox_proxy_enforce_write_syntax_guard(
    tmp_path: Path,
    backend_kind: str,
) -> None:
    """External tool_executors & sandbox proxies reject invalid .json/.py BEFORE hitting executor and heal cleanly."""
    write_calls: list[tuple[str, str]] = []

    def _raw_write(args: dict[str, Any]) -> dict[str, Any]:
        rel = str(args["path"])
        content = str(args["content"])
        write_calls.append((rel, content))
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {"ok": True, "path": rel, "bytes_written": len(content.encode("utf-8"))}

    class _ExternalSandboxProxy:
        """Duck-typed mirror of sg_eval's _SandboxToolRegistryProxy."""

        def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
            if name == "write_file":
                return _raw_write(arguments)
            return {"ok": False, "error": f"Unknown tool {name}"}

    write_tool_schema = [
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Write a UTF-8 file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                        "validate_syntax": {"type": "boolean"},
                    },
                    "required": ["path", "content"],
                    "additionalProperties": False,
                },
            },
        }
    ]

    observed_efforts: list[str] = []

    def completion_fn(
        *,
        messages: list[dict[str, Any]],
        reasoning_effort: str,
        turn_index: int,
        **_: Any,
    ) -> dict[str, Any]:
        observed_efforts.append(reasoning_effort)
        if turn_index == 1:
            # 1. Invalid JSON missing comma -> MUST be blocked BEFORE hitting executor!
            return {
                "tool_calls": [
                    {
                        "name": "write_file",
                        "arguments": {
                            "path": "brief.json",
                            "content": '{\n  "title": "Brief"\n  "count": 2\n}\n',
                        },
                    }
                ]
            }
        if turn_index == 2:
            # Verify Turn 1 syntax error surfaced exact line/col and executor was NEVER called!
            assert "not valid JSON" in str(messages[-1]["content"])
            assert "line 3" in str(messages[-1]["content"])
            assert len(write_calls) == 0
            # 2. Invalid Python SyntaxError -> MUST also be blocked BEFORE hitting executor!
            return {
                "tool_calls": [
                    {
                        "name": "write_file",
                        "arguments": {
                            "path": "helper.py",
                            "content": "def compute(x:\n    return x * 2\n",
                        },
                    }
                ]
            }
        if turn_index == 3:
            assert "SyntaxError" in str(messages[-1]["content"])
            assert "line 1" in str(messages[-1]["content"])
            assert len(write_calls) == 0
            # 3. Self-heal across all 4 normalizations/coercions in one clean turn!
            return {
                "tool_calls": [
                    {
                        "name": "write_file",
                        "arguments": {
                            "path": "fenced.json",
                            "content": '```json\n{"source": "fenced", "ok": true}\n```\n',
                        },
                    },
                    {
                        "name": "write_file",
                        "arguments": {
                            "path": "direct_dict.json",
                            "content": {"source": "dict", "urgent": [{"id": "em_001"}], "ok": True},
                        },
                    },
                    {
                        "name": "write_file",
                        "arguments": {
                            "path": "dbl_ws.json",
                            "content": '{\\n  "source": "dbl_ws",\\n  "ok": true\\n}',
                        },
                    },
                    {
                        "name": "write_file",
                        "arguments": {
                            "path": "py_lit.json",
                            "content": "{'source': 'py_lit', 'ok': True, 'items': [1, 2]}",
                        },
                    },
                    {
                        "name": "write_file",
                        "arguments": {
                            "path": "helper.py",
                            "content": "def compute(x: int) -> int:\n    return x * 2\n",
                        },
                    },
                ]
            }
        return {"content": "All valid files saved cleanly."}

    kwargs: dict[str, Any] = {
        "completion_fn": completion_fn,
        "tools": write_tool_schema,
        "workspace_root": tmp_path,
        "max_turns": 6,
    }
    if backend_kind == "external_proxy":
        kwargs["tool_registry"] = _ExternalSandboxProxy()
    else:
        kwargs["executors"] = {"write_file": _raw_write}

    async def _run() -> Any:
        async with SGAgent(**kwargs) as agent:
            return await agent.run("Write brief.json and helper.py.")

    res = asyncio.run(_run())
    assert res.success is True
    assert len(res.turns) == 4

    # Turns 1 & 2 failed cleanly BEFORE hitting the external executor; Turn 3 wrote all 5 valid files!
    assert res.turns[0].tool_errors == 1
    assert res.turns[1].tool_errors == 1
    assert res.turns[2].tool_errors == 0
    assert observed_efforts[1] == "high"
    assert observed_efforts[2] == "xhigh"
    assert not (tmp_path / "brief.json").exists()
    assert len(write_calls) == 5

    # Every single written JSON file is 100% valid double-quoted JSON!
    assert json.loads((tmp_path / "fenced.json").read_text(encoding="utf-8")) == {
        "source": "fenced",
        "ok": True,
    }
    assert json.loads((tmp_path / "direct_dict.json").read_text(encoding="utf-8")) == {
        "source": "dict",
        "urgent": [{"id": "em_001"}],
        "ok": True,
    }
    assert json.loads((tmp_path / "dbl_ws.json").read_text(encoding="utf-8")) == {
        "source": "dbl_ws",
        "ok": True,
    }
    assert json.loads((tmp_path / "py_lit.json").read_text(encoding="utf-8")) == {
        "source": "py_lit",
        "ok": True,
        "items": [1, 2],
    }
    assert "def compute(x: int) -> int:" in (tmp_path / "helper.py").read_text(encoding="utf-8")


def test_e2e_real_shell_quoting_recovery_and_inbox_triage_unsaved_nudge(tmp_path: Path) -> None:
    """E2E regression tests for f39db887 Qwen3-4B failures: shell quoting recovery & inbox triage nudge."""
    # Flow 1: Real ToolRegistry._run_shell mangled python3 -c quotes -> hint -> write_file succeeds!
    registry = ToolRegistry(ToolPolicy(workspace_root=tmp_path))

    def reconcile_fn(
        *,
        messages: list[dict[str, Any]],
        turn_index: int,
        **_: Any,
    ) -> dict[str, Any]:
        if turn_index == 1:
            return {
                "tool_calls": [
                    {
                        "name": "run_shell",
                        "arguments": {
                            "command": "python3 -c 'import json; print(json.dumps({\"raw_ledger_total\": 420.5}'"
                        },
                    }
                ]
            }
        if turn_index == 2:
            assert messages[-1]["role"] == "tool"
            assert _SHELL_QUOTING_HINT in str(messages[-1]["content"])
            return {
                "tool_calls": [
                    {
                        "name": "write_file",
                        "arguments": {
                            "path": "finance/reconciliation.json",
                            "content": '{"raw_ledger_total": 420.5}\n',
                        },
                    }
                ]
            }
        return {"content": "Saved finance/reconciliation.json cleanly.", "tool_calls": []}

    async def _run_reconcile() -> Any:
        async with SGAgent(
            completion_fn=reconcile_fn,
            tool_registry=registry,
            workspace_root=tmp_path,
            max_turns=5,
        ) as agent:
            return await agent.run(
                "Reconcile expenses and output `finance/reconciliation.json`."
            )

    res1 = asyncio.run(_run_reconcile())
    assert res1.success is True
    assert res1.turns[0].tool_errors == 1
    assert res1.turns[1].tool_errors == 0
    assert json.loads(
        (tmp_path / "finance" / "reconciliation.json").read_text(encoding="utf-8")
    ) == {"raw_ledger_total": 420.5}

    # Flow 2: Multi-read batch -> premature prose -> crisp targeted nudge -> write_file + action tool!
    drafted: list[dict[str, Any]] = []
    mail_store = {
        "em_1": "URGENT: Wire approval needed by 5pm.",
        "em_2": "FYI: Weekly newsletter.",
        "em_3": "URGENT: Production cert expires tomorrow.",
    }

    def mail_read(args: dict[str, Any]) -> dict[str, Any]:
        mid = str(args["id"])
        return {"ok": True, "id": mid, "body": mail_store[mid]}

    def mail_draft_reply(args: dict[str, Any]) -> dict[str, Any]:
        drafted.append(dict(args))
        return {"ok": True, "draft_id": f"dr_{len(drafted)}"}

    def write_file_exec(args: dict[str, Any]) -> dict[str, Any]:
        p = tmp_path / str(args["path"])
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(str(args["content"]), encoding="utf-8")
        return {"ok": True, "path": str(args["path"])}

    def triage_fn(
        *,
        messages: list[dict[str, Any]],
        turn_index: int,
        **_: Any,
    ) -> dict[str, Any]:
        if turn_index == 1:
            return {
                "tool_calls": [
                    {"name": "mail_read", "arguments": {"id": "em_1"}},
                    {"name": "mail_read", "arguments": {"id": "em_2"}},
                    {"name": "mail_read", "arguments": {"id": "em_3"}},
                ]
            }
        if turn_index == 2:
            # Premature prose reply with no tool calls!
            return {"content": "Urgent emails are em_1 and em_3.", "tool_calls": []}
        if turn_index == 3:
            last_user = str(messages[-1]["content"])
            assert "You have not saved the requested output file yet (`daily_brief.json`)." in last_user
            assert "Do not reply with prose" in last_user
            return {
                "tool_calls": [
                    {
                        "name": "mail_draft_reply",
                        "arguments": {"id": "em_1", "body": "Approved."},
                    },
                    {
                        "name": "write_file",
                        "arguments": {
                            "path": "daily_brief.json",
                            "content": '{"urgent": ["em_1", "em_3"]}\n',
                        },
                    },
                ]
            }
        return {"content": "Drafted reply and wrote daily_brief.json.", "tool_calls": []}

    async def _run_triage() -> Any:
        async with SGAgent(
            completion_fn=triage_fn,
            executors={
                "mail_read": mail_read,
                "mail_draft_reply": mail_draft_reply,
                "write_file": write_file_exec,
            },
            readonly_names=["mail_read"],
            workspace_root=tmp_path,
            max_turns=6,
        ) as agent:
            return await agent.run(
                "Read all emails, draft urgent replies, and write the triage summary to `daily_brief.json`."
            )

    res2 = asyncio.run(_run_triage())
    assert res2.success is True
    assert len(res2.turns) == 4
    assert len(drafted) == 1
    assert json.loads((tmp_path / "daily_brief.json").read_text(encoding="utf-8")) == {
        "urgent": ["em_1", "em_3"]
    }


@pytest.mark.parametrize(
    ("dialect", "oversized_turn", "minimal_edit_turn"),
    [
        (
            "qwen",
            '<tool_call>\n{"name": "edit_file", "arguments": {"path": "calc.py", "old_text": "'
            + ("# verbose whole-file paste padding line\\n" * 20)
            + 'def avg(xs):\\n    return sum(xs) / (len(xs) + 1)\\n", "new_text": "def avg(xs):\\n    return sum(xs) / len(xs)\\n"}}</tool_call>',
            '<tool_call>{"name": "edit_file", "arguments": {"path": "calc.py", "old_text": "len(xs) + 1", "new_text": "len(xs)"}}</tool_call>',
        ),
        (
            "gemma4",
            '<|tool_call>call:edit_file{path:<|"|>calc.py<|"|>, old_text:<|"|>'
            + ("# verbose whole-file paste padding line\n" * 20)
            + 'def avg(xs):\n    return sum(xs) / (len(xs) + 1)<|"|>, new_text:<|"|>def avg(xs):\n    return sum(xs) / len(xs)<|"|>}<tool_call|>',
            '<|tool_call>call:edit_file{path:<|"|>calc.py<|"|>, old_text:<|"|>len(xs) + 1<|"|>, new_text:<|"|>len(xs)<|"|>}<tool_call|>',
        ),
        (
            "xml_atem",
            '<atem:invoke name="edit_file"><atem:parameter name="path">calc.py</atem:parameter><atem:parameter name="old_text">'
            + ("# verbose whole-file paste padding line\n" * 20)
            + 'def avg(xs):</atem:parameter><atem:parameter name="new_text">def avg(xs):</atem:parameter></atem:invoke>',
            '<atem:invoke name="edit_file"><atem:parameter name="path">calc.py</atem:parameter><atem:parameter name="old_text">len(xs) + 1</atem:parameter><atem:parameter name="new_text">len(xs)</atem:parameter></atem:invoke>',
        ),
        (
            "llama_mistral",
            '[TOOL_CALLS] [{"name": "edit_file", "arguments": {"path": "calc.py", "old_text": "'
            + ("# verbose whole-file paste padding line\\n" * 20)
            + 'def avg(xs):\\n    return sum(xs) / (len(xs) + 1)\\n", "new_text": "def avg(xs):\\n    return sum(xs) / len(xs)\\n"}}]',
            '[TOOL_CALLS] [{"name": "edit_file", "arguments": {"path": "calc.py", "old_text": "len(xs) + 1", "new_text": "len(xs)"}}]',
        ),
    ],
)
def test_e2e_truncated_tool_call_recovery_across_all_dialects_live_asgi(
    tmp_path: Path,
    dialect: str,
    oversized_turn: str,
    minimal_edit_turn: str,
) -> None:
    """Verify real max_tokens truncation auto-recovers across Qwen, Gemma-4, XML_ATEM, and Llama/Mistral over live ASGI."""
    target = tmp_path / "calc.py"
    target.write_text("def avg(xs):\n    return sum(xs) / (len(xs) + 1)\n", encoding="utf-8")

    seen_messages: list[list[dict[str, Any]]] = []
    turn_counter = {"n": 0}

    def responder(req: GenerationRequest) -> str:
        seen_messages.append([dict(m) for m in req.messages])
        turn_counter["n"] += 1
        if turn_counter["n"] == 1:
            return oversized_turn
        if turn_counter["n"] == 2:
            assert req.messages[-1]["role"] == "user"
            assert req.messages[-1]["content"] == _TRUNCATED_TOOL_CALL_RECOVERY_MESSAGE
            return minimal_edit_turn
        return f"Recovered cleanly from truncated {dialect} tool call and fixed calc.py."

    backend = MockBackend(
        model_id=f"local-{dialect}",
        prefix_cache=RadixPrefixCache(block_size=256, cold_dir=None, max_ssd_bytes=0),
        responder=responder,
        token_delay_ms=0.0,
    )
    app = create_app(backend=backend)
    registry = ToolRegistry(ToolPolicy(workspace_root=tmp_path))

    async def _run() -> Any:
        async with SGAgent(
            app=app,
            model=f"local-{dialect}",
            tool_registry=registry,
            workspace_root=tmp_path,
            max_tokens=110,
            max_turns=5,
        ) as agent:
            return await agent.run("Fix the division bug in calc.py.")

    res = asyncio.run(_run())
    assert res.success is True
    assert res.stop_reason == "completed"
    assert len(res.turns) == 3
    assert res.turns[0].finish_reason == "length"
    assert res.turns[1].tool_calls_executed == 1
    assert res.turns[1].tool_errors == 0
    assert "return sum(xs) / (len(xs))" in target.read_text(encoding="utf-8")

    # Append-only prefix invariant strictly preserved across all 3 turns
    assert len(seen_messages) == 3
    for idx in range(1, len(seen_messages)):
        prev = seen_messages[idx - 1]
        curr = seen_messages[idx]
        assert len(curr) > len(prev)
        assert curr[: len(prev)] == prev
