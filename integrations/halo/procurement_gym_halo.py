"""Halo environment for the multi-turn invoice task (async GRPO with environments).

The policy sees the invoice, fetches the PO, goods receipts, contract, vendor master and invoice
history through native tool calls, and ends the episode with its JSON answer. The episode's
objective is procurement-gym's deterministic grade in [0, 1].

Dataset rows come from `procurement-gym build --task invoice_agent`: `prompt` (the first user
turn), `answer` (the reference, a JSON string) and `case` (the documents the tools serve, a JSON
string). Pass `case` through with `context_fields: [case]`.

Registration: Halo resolves `environment_type` inside every Ray actor, and an actor's registry
holds only what `halo/environments/registry.py` registers at import, so a registration made in a
launch script is not enough (Halo's custom-environment guide says the same). Add two lines to the
end of `_register_builtins()` in your Halo checkout:

    from procurement_gym_halo import register
    register()

with this directory on PYTHONPATH and procurement-gym installed in the image.
"""

from __future__ import annotations

import json
from typing import Any

from halo.environments.episodes.episode_keys import ANSWER_KEY, COMPLETED_KEY, CONTEXT_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter

from procurement_gym.tasks.invoice import grade
from procurement_gym.tasks.invoice.prompts import AGENT_SYSTEM_PROMPT
from procurement_gym.tasks.invoice.tools import TOOL_SPECS, call_tool

ENVIRONMENT_NAME = "procurement_invoice_agent"


def _documents_for_active_episode() -> dict:
    # One environment instance serves concurrent episodes; Halo binds the episode being stepped
    # to a context variable, so a handler reads its own case from there.
    trajectory = NativeToolUseEnvironment.active_trajectory()
    if trajectory is None:
        raise RuntimeError("procurement tool called outside an episode")
    context = trajectory.info.get(CONTEXT_KEY) or {}
    case = context.get("case")
    if case is None:
        raise RuntimeError("dataset row has no `case` column; set context_fields: [case]")
    return json.loads(case) if isinstance(case, str) else case


def _handler(tool_name: str):
    def handler(**arguments: Any) -> str:
        return call_tool(_documents_for_active_episode(), tool_name, arguments)

    handler.__name__ = tool_name
    return handler


def build_tool_registry() -> NativeToolRegistry:
    registry = NativeToolRegistry()
    for spec in TOOL_SPECS:
        registry = registry.register(
            NativeTool(
                name=spec["name"],
                description=spec["description"],
                parameters=[
                    ToolParameter(name=name, type="string", description=description)
                    for name, description in spec["parameters"].items()
                ],
                handler=_handler(spec["name"]),
            )
        )
    return registry


class InvoiceAgentEnvironment(NativeToolUseEnvironment):
    DEFAULT_MAX_TURNS = 10
    requires_answer = True

    def __init__(self, **kwargs: Any):
        if not kwargs.get("system_prompt"):
            kwargs["system_prompt"] = AGENT_SYSTEM_PROMPT
        super().__init__(tool_registry=build_tool_registry(), **kwargs)

    @staticmethod
    def _reference(context: dict) -> dict:
        answer = context.get(ANSWER_KEY)
        return json.loads(answer) if isinstance(answer, str) else answer

    def _grade_episode(self, trajectory, context=None) -> EpisodeGrade:
        if not trajectory.info.get(COMPLETED_KEY):
            return EpisodeGrade(0.0)
        context = context or trajectory.info.get(CONTEXT_KEY) or {}
        result = grade(trajectory.info.get("final_response", ""), self._reference(context))
        return EpisodeGrade(result.reward)

    def rollout_metrics(self, trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        context = trajectory.info.get(CONTEXT_KEY) or {}
        if trajectory.info.get(COMPLETED_KEY) and context.get(ANSWER_KEY) is not None:
            result = grade(trajectory.info.get("final_response", ""), self._reference(context))
            metrics.update(
                {
                    "outcome/parsed": float(result.parsed),
                    "outcome/decision_correct": float(result.decision_correct),
                    "outcome/exception_f1": result.exception_f1,
                    "outcome/amount_correct": float(result.amount_correct),
                    "outcome/paid_blocked_invoice": float(result.paid_blocked_invoice),
                }
            )
        return metrics


def register() -> None:
    from halo.environments.registry import register_environment

    register_environment(
        ENVIRONMENT_NAME, lambda config: InvoiceAgentEnvironment(**config), override=True
    )
