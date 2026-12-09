"""Corporate expense fraud & statement audit tasks (verifiable RLVR + tool-use).

Three task shapes built on the same eight deterministic spend-policy rules:
- ``expense_audit``: single transaction with full context.
- ``expense_statement``: a full month of 8-30 transactions with positional history.
- ``expense_statement_agent``: multi-turn tool-use audit starting from the statement header.
"""

from __future__ import annotations

from procurement_gym.tasks.expense_audit.agent import (
    AGENT_SYSTEM_PROMPT,
    TOOL_NAMES,
    TOOL_SPECS,
    ToolError,
    call_tool,
    make_agent_row,
    rebuild_from_tools,
    reference_episode,
    reference_episode_chunked,
    reference_episode_reverse,
)
from procurement_gym.tasks.expense_audit.baselines import (
    BASELINES,
    STATEMENT_BASELINES,
    evaluate_single,
    evaluate_statement,
)
from procurement_gym.tasks.expense_audit.generator import DECOYS, generate
from procurement_gym.tasks.expense_audit.grader import (
    FLAG_SEVERITY_WEIGHTS,
    grade,
    grade_statement,
    parse,
    parse_findings,
    score,
    score_statement,
)
from procurement_gym.tasks.expense_audit.policy import (
    BLOCKED_MCCS,
    DECISIONS,
    FLAGS,
    MEAL_CAP_PER_ATTENDEE,
    RECEIPT_REQUIRED_OVER,
    REJECT_FLAGS,
    SPLIT_WINDOW_DAYS,
    SYSTEM_PROMPT,
    decision_for,
)
from procurement_gym.tasks.expense_audit.solver import independent_solve, solve
from procurement_gym.tasks.expense_audit.statement import (
    STATEMENT_SYSTEM_PROMPT,
    generate_statement,
    independent_solve_statement,
    make_statement_row,
    solve_statement,
    solve_statement_with_rules,
)

__all__ = [
    "AGENT_SYSTEM_PROMPT",
    "BASELINES",
    "BLOCKED_MCCS",
    "DECISIONS",
    "DECOYS",
    "FLAGS",
    "FLAG_SEVERITY_WEIGHTS",
    "MEAL_CAP_PER_ATTENDEE",
    "RECEIPT_REQUIRED_OVER",
    "REJECT_FLAGS",
    "SPLIT_WINDOW_DAYS",
    "STATEMENT_BASELINES",
    "STATEMENT_SYSTEM_PROMPT",
    "SYSTEM_PROMPT",
    "TOOL_NAMES",
    "TOOL_SPECS",
    "ToolError",
    "call_tool",
    "decision_for",
    "evaluate_single",
    "evaluate_statement",
    "generate",
    "generate_statement",
    "grade",
    "grade_statement",
    "independent_solve",
    "independent_solve_statement",
    "make_agent_row",
    "make_statement_row",
    "parse",
    "parse_findings",
    "rebuild_from_tools",
    "reference_episode",
    "reference_episode_chunked",
    "reference_episode_reverse",
    "score",
    "score_statement",
    "solve",
    "solve_statement",
    "solve_statement_with_rules",
]
