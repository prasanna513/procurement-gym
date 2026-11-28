"""A framework-neutral episode loop for the tool-use invoice task.

`run_invoice_episode` drives any policy that maps (messages, tools) to an assistant message in
OpenAI chat format. The evaluation script plugs an HTTP client in; the tests plug in a scripted
policy; trainers with their own rollout loop (Halo, below in integrations/) reuse the same tools
and grader instead.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field

from procurement_gym.tasks.invoice import grade, solve
from procurement_gym.tasks.invoice import prompts as inv_prompts
from procurement_gym.tasks.invoice.tools import call_tool, openai_tools

Policy = Callable[[list[dict], list[dict]], dict]


@dataclass
class EpisodeResult:
    reward: float
    grade: dict
    turns: int
    tool_calls: int
    finished: bool
    messages: list[dict] = field(default_factory=list)


def run_invoice_episode(
    documents: dict, policy: Policy, max_turns: int = 10, truth: dict | None = None
) -> EpisodeResult:
    truth = truth or solve(documents)
    tools = openai_tools()
    messages = inv_prompts.agent_messages(documents)
    tool_calls = 0
    for turn in range(1, max_turns + 1):
        reply = policy(messages, tools)
        calls = reply.get("tool_calls") or []
        messages.append(
            {"role": "assistant", "content": reply.get("content") or "", "tool_calls": calls}
            if calls
            else {"role": "assistant", "content": reply.get("content") or ""}
        )
        if not calls:
            result = grade(reply.get("content") or "", truth)
            return EpisodeResult(result.reward, result.as_dict(), turn, tool_calls, True, messages)
        for call in calls:
            tool_calls += 1
            fn = call.get("function", {})
            try:
                arguments = json.loads(fn.get("arguments") or "{}")
                if not isinstance(arguments, dict):
                    raise ValueError("arguments must be a JSON object")
                output = call_tool(documents, fn.get("name", ""), arguments)
            except (json.JSONDecodeError, ValueError) as exc:
                output = f"Could not read the tool arguments: {exc}"
            messages.append({"role": "tool", "tool_call_id": call.get("id", ""), "content": output})
    return EpisodeResult(
        0.0, {"reward": 0.0, "feedback": "ran out of turns"}, max_turns, tool_calls, False, messages
    )
