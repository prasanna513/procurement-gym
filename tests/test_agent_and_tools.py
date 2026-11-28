"""The tool-use episode: a scripted agent that does the work earns 1.0; a stuck one earns 0."""

from __future__ import annotations

import json

from procurement_gym.agent import run_invoice_episode
from procurement_gym.tasks.invoice import generate_case, solve
from procurement_gym.tasks.invoice.tools import call_tool, openai_tools

LOOKUPS = [
    ("get_purchase_order", "po_number"),
    ("get_goods_receipts", "po_number"),
    ("get_contract", "supplier_id"),
    ("get_vendor_master", "supplier_id"),
    ("get_invoice_history", "supplier_id"),
]


def _scripted_reviewer():
    """Fetches every document with tools, then answers with the reference solver's output."""

    def policy(messages, tools):
        assert {t["function"]["name"] for t in tools} == {name for name, _ in LOOKUPS}
        fetched = [m for m in messages if m["role"] == "tool"]
        invoice = json.loads(messages[1]["content"].split("```json\n", 1)[1].rsplit("```", 1)[0])
        if not fetched:
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": f"call_{i}",
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps({arg: invoice[arg]})},
                    }
                    for i, (name, arg) in enumerate(LOOKUPS)
                ],
            }
        docs = {
            "invoice": invoice,
            "purchase_order": json.loads(fetched[0]["content"]),
            "goods_receipts": json.loads(fetched[1]["content"]),
            "contract": json.loads(fetched[2]["content"]),
            "vendor_master": json.loads(fetched[3]["content"]),
            "invoice_history": json.loads(fetched[4]["content"]),
        }
        return {"content": json.dumps(solve(docs))}

    return policy


def test_agent_that_fetches_and_reasons_scores_one():
    for seed in range(25):
        case = generate_case(seed)
        result = run_invoice_episode(case.documents, _scripted_reviewer())
        assert result.finished and result.reward == 1.0, (seed, result.grade)
        assert result.tool_calls == 5 and result.turns == 2


def test_agent_that_never_answers_runs_out_of_turns():
    def stuck(messages, tools):
        return {
            "content": "",
            "tool_calls": [
                {
                    "id": "x",
                    "function": {"name": "get_contract", "arguments": '{"supplier_id": "?"}'},
                }
            ],
        }

    result = run_invoice_episode(generate_case(1).documents, stuck, max_turns=3)
    assert not result.finished and result.reward == 0.0


def test_tools_answer_wrong_ids_and_bad_calls_in_text():
    docs = generate_case(2).documents
    assert "No purchase order" in call_tool(docs, "get_purchase_order", {"po_number": "PO-1"})
    assert "needs argument" in call_tool(docs, "get_contract", {})
    assert "Unknown tool" in call_tool(docs, "delete_vendor", {"supplier_id": "x"})
    po = docs["purchase_order"]["po_number"]
    assert (
        json.loads(call_tool(docs, "get_purchase_order", {"po_number": po.lower()}))
        == docs["purchase_order"]
    )


def test_an_empty_turn_is_nudged_not_graded():
    """A provider can return a turn with no text and no tool call; the model gets another go."""
    reviewer = _scripted_reviewer()
    served = {"empty_sent": False}

    def flaky(messages, tools):
        if not served["empty_sent"] and any(m["role"] == "tool" for m in messages):
            served["empty_sent"] = True
            return {"content": "", "tool_calls": None}
        return reviewer(messages, tools)

    result = run_invoice_episode(generate_case(4).documents, flaky)
    assert result.finished and result.reward == 1.0 and result.empty_turns == 1
    assert any(
        m["role"] == "user" and "nothing was recorded" in m["content"] for m in result.messages
    )


def test_endless_empty_turns_end_the_episode_unfinished():
    result = run_invoice_episode(
        generate_case(4).documents, lambda m, t: {"content": "  "}, max_empty_turn_recoveries=2
    )
    assert not result.finished and result.reward == 0.0 and result.empty_turns == 3
    assert result.grade["feedback"] == "too many empty turns"


def test_reasoning_is_carried_into_the_next_turn():
    reviewer = _scripted_reviewer()
    seen = []

    def thinker(messages, tools):
        seen.append([m.get("reasoning") for m in messages if m["role"] == "assistant"])
        return {**reviewer(messages, tools), "reasoning": "fetch everything first"}

    run_invoice_episode(generate_case(6).documents, thinker)
    assert seen[-1] == ["fetch everything first"]


def test_tool_schemas_are_valid_openai_functions():
    for tool in openai_tools():
        fn = tool["function"]
        assert tool["type"] == "function" and fn["parameters"]["type"] == "object"
        assert set(fn["parameters"]["required"]) == set(fn["parameters"]["properties"])
