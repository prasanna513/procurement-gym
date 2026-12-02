"""Single-turn GRPO with Hugging Face TRL on one GPU: the fastest way to see the reward move.

    pip install -e ".[trl]"
    procurement-gym build --task invoice_exceptions --train 2000 --validation 0 --test 200
    python integrations/trl/grpo_single_turn.py --task invoice_exceptions \
        --model Qwen/Qwen3-1.7B --data data/invoice_exceptions/train.jsonl

The reward function is procurement-gym's grader. TRL passes every extra dataset column to reward
functions as a keyword argument, so `answer` and `task` arrive alongside the completions.
"""

from __future__ import annotations

import argparse

from datasets import load_dataset
from trl import GRPOConfig, GRPOTrainer

from procurement_gym.rewards import score


def _text(completion) -> str:
    # Conversational prompts yield completions as a list of messages.
    if isinstance(completion, list):
        return completion[-1].get("content", "") if completion else ""
    return completion


def procurement_reward(completions, answer, task, **_) -> list[float]:
    return [score(t, _text(c), a) for c, a, t in zip(completions, answer, task, strict=True)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--task",
        default="invoice_exceptions",
        choices=["invoice_exceptions", "early_payment", "duplicate_payments"],
    )
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--data", required=True)
    parser.add_argument("--output-dir", default="checkpoints/trl-grpo")
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--num-generations", type=int, default=8)
    parser.add_argument("--max-completion-length", type=int, default=1536)
    parser.add_argument("--max-prompt-length", type=int, default=8192)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    args = parser.parse_args()

    train = load_dataset("json", data_files=args.data, split="train")
    options = {
        "output_dir": args.output_dir,
        "max_steps": args.max_steps,
        "num_generations": args.num_generations,
        "per_device_train_batch_size": args.num_generations,
        "max_completion_length": args.max_completion_length,
        "learning_rate": args.learning_rate,
        "logging_steps": 1,
        "save_steps": 50,
        "bf16": True,
    }
    # Invoice prompts carry six documents (2-6k tokens). Older TRL releases default
    # max_prompt_length to 512 and would silently cut the documents off, so lift it where the
    # field exists.
    if "max_prompt_length" in GRPOConfig.__dataclass_fields__:
        options["max_prompt_length"] = args.max_prompt_length
    config = GRPOConfig(**options)
    trainer = GRPOTrainer(
        model=args.model,
        reward_funcs=procurement_reward,
        args=config,
        train_dataset=train,
    )
    trainer.train()


if __name__ == "__main__":
    main()
