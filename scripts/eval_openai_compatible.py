"""Score any OpenAI-compatible chat endpoint on a procurement-gym split.

Works with OpenRouter, a local vLLM or SGLang server, or any other /chat/completions endpoint.

    export OPENAI_BASE_URL=https://openrouter.ai/api/v1
    export OPENAI_API_KEY=...
    python scripts/eval_openai_compatible.py --task invoice_agent \
        --data data/invoice_agent/test.jsonl --model openai/gpt-oss-20b --limit 100

Uses only the standard library, so it runs anywhere the package does. Writes one JSON line per
episode (reward, grade breakdown, turns, tokens, cost) to --out, and prints the mean reward by
difficulty with total token usage. On OpenRouter the provider-reported cost of every call is
recorded as well.

An episode whose API call fails after retries is recorded as an error and left out of the mean:
a provider outage is not the model scoring 0.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from procurement_gym.agent import run_invoice_episode  # noqa: E402
from procurement_gym.rewards import score_detailed  # noqa: E402

RETRYABLE = (408, 409, 429, 500, 502, 503, 504)
EXIT_OUT_OF_CREDIT = 3


class OutOfCredit(RuntimeError):
    """The provider refused a request for lack of credit (HTTP 402)."""


def chat(base_url: str, api_key: str, payload: dict, retries: int = 4) -> dict:
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                body = json.loads(response.read())
            if body.get("choices"):
                return body
            # OpenRouter reports some upstream failures as a 200 carrying an error and no choices.
            error = body.get("error") or {}
            if attempt == retries or error.get("code") not in RETRYABLE:
                raise RuntimeError(f"no choices in response: {error or body}")
        except urllib.error.HTTPError as exc:
            if exc.code == 402:
                # Out of credit. Every later request would fail the same way, so the run stops
                # rather than recording hundreds of failures.
                detail = exc.read().decode(errors="replace")[:300]
                raise OutOfCredit(f"HTTP 402: {detail}") from exc
            if exc.code not in RETRYABLE or attempt == retries:
                detail = exc.read().decode(errors="replace")[:300]
                raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt == retries:
                raise RuntimeError(f"connection failed: {exc}") from exc
        time.sleep(2**attempt)
    raise RuntimeError("unreachable")


class Meter:
    """Token and cost totals for one episode."""

    def __init__(self) -> None:
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cost = 0.0

    def add(self, usage: dict | None) -> None:
        usage = usage or {}
        self.calls += 1
        self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
        self.completion_tokens += int(usage.get("completion_tokens") or 0)
        self.cost += float(usage.get("cost") or 0.0)

    def as_dict(self) -> dict:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cost_usd": round(self.cost, 6),
        }


def make_policy(args: argparse.Namespace, meter: Meter):
    openrouter = "openrouter.ai" in args.base_url

    def policy(messages: list[dict], tools: list[dict] | None) -> dict:
        payload = {"model": args.model, "messages": messages, "temperature": args.temperature}
        payload.update(args.extra_body)
        if args.max_tokens:
            payload["max_tokens"] = args.max_tokens
        if tools:
            payload["tools"] = tools
        if openrouter:
            payload["usage"] = {"include": True}  # OpenRouter returns usage.cost per call
        body = chat(args.base_url, args.api_key, payload)
        meter.add(body.get("usage"))
        message = body["choices"][0]["message"]
        reply = {"content": message.get("content") or "", "tool_calls": message.get("tool_calls")}
        # Carried into the next turn by the episode loop (see procurement_gym/agent.py).
        for key in ("reasoning", "reasoning_details"):
            if message.get(key):
                reply[key] = message[key]
        return reply

    return policy


def run_one(args: argparse.Namespace, row: dict, stop: threading.Event) -> dict:
    """One episode. Returns a record, or {"skipped": True, ...} once the run has been stopped."""
    meter = Meter()
    policy = make_policy(args, meter)
    record: dict = {"id": row["id"], "difficulty": row["difficulty"]}
    if stop.is_set():
        return {**record, "skipped": True, "usage": meter.as_dict()}
    try:
        if args.task == "invoice_agent":
            result = run_invoice_episode(
                json.loads(row["case"]), policy, args.max_turns, json.loads(row["answer"])
            )
            final = result.messages[-1].get("content", "") if result.finished else ""
            record.update(
                {
                    "reward": result.reward,
                    "grade": result.grade,
                    "turns": result.turns,
                    "tool_calls": result.tool_calls,
                    "empty_turns": result.empty_turns,
                    "finished": result.finished,
                    "completion": final,
                }
            )
        else:
            reply = policy(row["prompt"], None)["content"]
            grade = score_detailed(args.task, reply, row["answer"])
            record.update({"reward": grade["reward"], "grade": grade, "completion": reply})
    except OutOfCredit as exc:
        stop.set()
        return {**record, "skipped": True, "error": str(exc)[:500], "usage": meter.as_dict()}
    except Exception as exc:  # noqa: BLE001 - one failed episode must not end the run
        record.update({"reward": None, "error": f"{type(exc).__name__}: {exc}"[:500]})
    record["usage"] = meter.as_dict()
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--task",
        required=True,
        choices=["invoice_exceptions", "invoice_agent", "early_payment", "duplicate_payments"],
    )
    parser.add_argument("--data", required=True, help="a JSONL split written by `build`")
    parser.add_argument("--model", required=True)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8, help="episodes run concurrently")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=0)
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--out", default="results/eval.jsonl")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="keep the scored episodes already in --out and run only the missing or failed ones",
    )
    parser.add_argument(
        "--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
    )
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    parser.add_argument(
        "--extra-body",
        default="{}",
        help='JSON object merged into every request, e.g. \'{"reasoning": {"enabled": true}}\' '
        "to turn a model's thinking on. Base and trained models must be measured with the same "
        "settings, so record this next to every number it produces.",
    )
    args = parser.parse_args()
    if not args.api_key:
        parser.error("set OPENAI_API_KEY or pass --api-key")
    try:
        args.extra_body = json.loads(args.extra_body)
    except ValueError as exc:
        parser.error(f"--extra-body is not JSON: {exc}")
    if not isinstance(args.extra_body, dict):
        parser.error("--extra-body must be a JSON object")

    with open(args.data, encoding="utf-8") as src:
        rows = [json.loads(line) for _, line in zip(range(args.limit), src, strict=False)]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kept: list[dict] = []
    if args.resume and out_path.exists():
        wanted = {row["id"] for row in rows}
        with out_path.open(encoding="utf-8") as fh:
            kept = [
                r for r in map(json.loads, fh) if r.get("reward") is not None and r["id"] in wanted
            ]
        done = {r["id"] for r in kept}
        rows = [row for row in rows if row["id"] not in done]
        print(f"resuming: {len(kept)} scored episodes kept, {len(rows)} to run")

    stop = threading.Event()
    this_run = Meter()
    new_records: list[dict] = []
    skipped = 0
    with out_path.open("w", encoding="utf-8") as out, ThreadPoolExecutor(args.workers) as pool:
        for record in kept:
            out.write(json.dumps(record) + "\n")
        futures = [pool.submit(run_one, args, row, stop) for row in rows]
        for future in as_completed(futures):
            record = future.result()
            usage = record["usage"]
            this_run.calls += usage["calls"]
            this_run.prompt_tokens += usage["prompt_tokens"]
            this_run.completion_tokens += usage["completion_tokens"]
            this_run.cost += usage["cost_usd"]
            if record.get("skipped"):
                skipped += 1
                continue  # not written: a later --resume runs it
            out.write(json.dumps(record) + "\n")
            out.flush()
            new_records.append(record)
            if record["reward"] is None:
                print(f"{record['id']}  {record['difficulty']:<6}  ERROR {record['error']}")
            else:
                print(f"{record['id']}  {record['difficulty']:<6}  reward={record['reward']:.3f}")

    records = kept + new_records
    scored = [r for r in records if r["reward"] is not None]
    errors = len(records) - len(scored)
    print(f"\n{args.model} on {args.task}")
    for split in ("all", "easy", "medium", "hard"):
        scores = [r["reward"] for r in scored if split == "all" or r["difficulty"] == split]
        if scores:
            print(f"  {split:<6} n={len(scores):<4} mean reward {sum(scores) / len(scores):.3f}")
    print(f"  errors {errors} of {len(records)} episodes (excluded from the means)")
    print(
        f"  this run: {this_run.prompt_tokens:,} prompt + {this_run.completion_tokens:,} "
        f"completion tokens over {this_run.calls} calls, provider-reported cost "
        f"${this_run.cost:.4f}"
    )
    if stop.is_set():
        print(
            f"  STOPPED: the provider is out of credit; {skipped} episodes not run. "
            "Add credit, then rerun with --resume."
        )
        sys.exit(EXIT_OUT_OF_CREDIT)


if __name__ == "__main__":
    main()
