"""Score any OpenAI-compatible chat endpoint on a procurement-gym split.

Works with OpenRouter, a local vLLM or SGLang server, or any other /chat/completions endpoint.

    export OPENAI_BASE_URL=https://openrouter.ai/api/v1
    export OPENAI_API_KEY=...
    python scripts/eval_openai_compatible.py --task invoice_agent \
        --data data/invoice_agent/test.jsonl --model openai/gpt-oss-20b --limit 100

Uses only the standard library, so it runs anywhere the package does. Writes one JSON line per
episode (reward, grade breakdown, turns) to --out, and prints the mean reward by difficulty.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from procurement_gym.agent import run_invoice_episode  # noqa: E402
from procurement_gym.rewards import score_detailed  # noqa: E402


def chat(base_url: str, api_key: str, payload: dict, retries: int = 4) -> dict:
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as exc:
            if exc.code not in (408, 429, 500, 502, 503, 504) or attempt == retries:
                raise
        except urllib.error.URLError:
            if attempt == retries:
                raise
        time.sleep(2**attempt)
    raise RuntimeError("unreachable")


def make_policy(args: argparse.Namespace):
    def policy(messages: list[dict], tools: list[dict] | None) -> dict:
        payload = {"model": args.model, "messages": messages, "temperature": args.temperature}
        if args.max_tokens:
            payload["max_tokens"] = args.max_tokens
        if tools:
            payload["tools"] = tools
        message = chat(args.base_url, args.api_key, payload)["choices"][0]["message"]
        return {"content": message.get("content") or "", "tool_calls": message.get("tool_calls")}

    return policy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--task", required=True, choices=["invoice_exceptions", "invoice_agent", "early_payment"]
    )
    parser.add_argument("--data", required=True, help="a JSONL split written by `build`")
    parser.add_argument("--model", required=True)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=0)
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--out", default="results/eval.jsonl")
    parser.add_argument(
        "--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
    )
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    args = parser.parse_args()
    if not args.api_key:
        parser.error("set OPENAI_API_KEY or pass --api-key")

    policy = make_policy(args)
    by_difficulty: dict[str, list[float]] = defaultdict(list)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.data, encoding="utf-8") as src, open(args.out, "w", encoding="utf-8") as out:
        for i, line in enumerate(src):
            if i >= args.limit:
                break
            row = json.loads(line)
            if args.task == "invoice_agent":
                result = run_invoice_episode(
                    json.loads(row["case"]), policy, args.max_turns, json.loads(row["answer"])
                )
                record = {
                    "reward": result.reward,
                    "grade": result.grade,
                    "turns": result.turns,
                    "tool_calls": result.tool_calls,
                }
            else:
                reply = policy(row["prompt"], None)["content"]
                grade = score_detailed(args.task, reply, row["answer"])
                record = {"reward": grade["reward"], "grade": grade, "completion": reply}
            record.update({"id": row["id"], "difficulty": row["difficulty"]})
            out.write(json.dumps(record) + "\n")
            by_difficulty[row["difficulty"]].append(record["reward"])
            by_difficulty["all"].append(record["reward"])
            print(f"{row['id']}  {row['difficulty']:<6}  reward={record['reward']:.3f}")

    print(f"\n{args.model} on {args.task}")
    for split in ("all", "easy", "medium", "hard"):
        scores = by_difficulty.get(split)
        if scores:
            print(f"  {split:<6} n={len(scores):<4} mean reward {sum(scores) / len(scores):.3f}")


if __name__ == "__main__":
    main()
