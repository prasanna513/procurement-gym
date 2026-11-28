"""A framework-neutral episode loop for the tool-use invoice task.

`run_invoice_episode` drives any policy that maps (messages, tools) to an assistant message in
OpenAI chat format. The evaluation script plugs an HTTP client in; the tests plug in a scripted
policy; trainers with their own rollout loop (Halo, in integrations/) reuse the same tools and
grader instead.

The episode semantics follow Halo's native tool-use environment, so an evaluation here measures
what training there optimises:
- A turn with neither text nor a tool call is not an answer. The model is told nothing was
  recorded and gets another turn, at most `max_empty_turn_recoveries` times, all inside
  `max_turns`. Providers do return such turns (observed: gpt-oss-20b on Amazon Bedrock via
  OpenRouter, finish_reason "stop" with empty content and empty reasoning); scoring one as a
  final answer would grade a serving hiccup, not the model.
- Reasoning the provider returns with a turn (`reasoning`, `reasoning_details`) is carried into
  the next request, as reasoning models trained on multi-turn tool use expect.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field

from procurement_gym.tasks.invoice import grade, solve
from procurement_gym.tasks.invoice import prompts as inv_prompts
from procurement_gym.tasks.invoice.tools import call_tool, openai_tools

Policy = Callable[[list[dict], list[dict]], dict]

# Same facts Halo's NativeToolUseEnvironment states; it asks for the action, not for brevity.
EMPTY_TURN_NUDGE = (
    "Your previous turn ended without a tool call or an answer, so nothing was recorded. Make "
    "your tool call now, or give your final answer, with the best solution you have."
)
_CARRIED_FIELDS = ("reasoning", "reasoning_details")


@dataclass
class EpisodeResult:
    reward: float
    grade: dict
    turns: int
    tool_calls: int
    finished: bool
    empty_turns: int = 0
    messages: list[dict] = field(default_factory=list)


def run_invoice_episode(
    documents: dict,
    policy: Policy,
    max_turns: int = 10,
    truth: dict | None = None,
    max_empty_turn_recoveries: int = 2,
) -> EpisodeResult:
    truth = truth or solve(documents)
    tools = openai_tools()
    messages = inv_prompts.agent_messages(documents)
    tool_calls = 0
    empty_turns = 0
    for turn in range(1, max_turns + 1):
        reply = policy(messages, tools)
        calls = reply.get("tool_calls") or []
        content = reply.get("content") or ""

        if not calls and not content.strip():
            empty_turns += 1
            if empty_turns > max_empty_turn_recoveries:
                break
            messages.append({"role": "user", "content": EMPTY_TURN_NUDGE})
            continue

        assistant = {"role": "assistant", "content": content}
        if calls:
            assistant["tool_calls"] = calls
        assistant.update({k: reply[k] for k in _CARRIED_FIELDS if reply.get(k)})
        messages.append(assistant)

        if not calls:
            result = grade(content, truth)
            return EpisodeResult(
                result.reward, result.as_dict(), turn, tool_calls, True, empty_turns, messages
            )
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
    feedback = (
        "too many empty turns" if empty_turns > max_empty_turn_recoveries else ("ran out of turns")
    )
    return EpisodeResult(
        0.0, {"reward": 0.0, "feedback": feedback}, turn, tool_calls, False, empty_turns, messages
    )
