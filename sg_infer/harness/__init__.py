"""sg-harness: Co-designed Apple Silicon local-model agent harness for sg-infer."""

from __future__ import annotations

from sg_infer.harness.agent_loop import (
    AdaptiveEffortRouter,
    AgentRunResult,
    SGAgent,
    StreamingASGITransport,
    TurnTelemetry,
)
from sg_infer.harness.hermes_smoke import (
    HermesSmokeReport,
    LiveAgentBenchmarkReport,
    generate_hermes_config,
    run_live_model_agent_benchmark,
    run_multi_turn_agent_smoke,
)
from sg_infer.harness.mcp_client import MCPStdioClient
from sg_infer.harness.memory_skills import (
    BoundedMemoryStore,
    SessionSearchIndex,
    SkillLibrary,
    build_memory_skill_tools,
)
from sg_infer.harness.prefix_context import (
    PrefixLockedSession,
    PrefixPreservingCompactor,
)
from sg_infer.harness.tools import (
    ToolExecutionResult,
    ToolPolicy,
    ToolRegistry,
    ToolSpec,
)
from sg_infer.harness.tui import (
    HarnessTUI,
    HUDMetrics,
    render_hud_bar,
    run_interactive_session,
)

__all__ = [
    "AdaptiveEffortRouter",
    "AgentRunResult",
    "BoundedMemoryStore",
    "HUDMetrics",
    "HarnessTUI",
    "HermesSmokeReport",
    "LiveAgentBenchmarkReport",
    "MCPStdioClient",
    "PrefixLockedSession",
    "PrefixPreservingCompactor",
    "SGAgent",
    "SessionSearchIndex",
    "SkillLibrary",
    "StreamingASGITransport",
    "ToolExecutionResult",
    "ToolPolicy",
    "ToolRegistry",
    "ToolSpec",
    "TurnTelemetry",
    "build_memory_skill_tools",
    "generate_hermes_config",
    "render_hud_bar",
    "run_interactive_session",
    "run_live_model_agent_benchmark",
    "run_multi_turn_agent_smoke",
]
