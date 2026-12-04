"""Fine-tune GPT-2 on Nectar, then use REINFORCE to learn a response format.

The rule reward is +1 when both format conditions are met. Partial credit is
given for either condition alone, and -0.1 is given when neither is met. This
keeps the assignment's transparent rule-based reward while reducing sparse
feedback during policy-gradient training.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from app.llm_policy import (
    ADAPTER_DIR,
    BASE_MODEL,
    FORMAT_PREFIX,
    FORMAT_SUFFIX,
    format_prompt,
    format_reward,
)

DATASET_NAME = "berkeley-nest/Nectar"


class NectarPairs(Dataset):
    def __init__(self, rows: list[dict]):
        self.examples: list[tuple[str, str]] = []
        for row in rows:
            prompt = str(row.get("prompt", "")).strip()
            answers = row.get("answers") or []
            ranked = [answer for answer in answers if isinstance(answer, dict) and answer.get("answer")]
            if prompt and ranked:
                best = min(ranked, key=lambda answer: int(answer.get("rank", 10**9)))
                self.examples.append((prompt, str(best["answer"]).strip()))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> tuple[str, str]:
        return self.examples[index]


def load_nectar(max_samples: int, test_fraction: float, seed: int) -> tuple[list[dict], list[dict]]:
    """Stream Nectar and create deterministic train/test partitions."""
    from datasets import load_dataset

    dataset = load_dataset(DATASET_NAME, split="train", streaming=True)
    rows = list(dataset.take(max_samples))
    if len(rows) < 2:
        raise RuntimeError(f"Nectar returned only {len(rows)} usable rows.")
    random.Random(seed).shuffle(rows)
    split_at = max(1, min(len(rows) - 1, round(len(rows) * (1 - test_fraction))))
    return rows[:split_at], rows[split_at:]


def nectar_question(prompt: str) -> str:
    """Remove Nectar's chat-role wrapper while retaining the user question."""
    return prompt.split("Assistant:", 1)[0].replace("Human:", "", 1).strip()


def make_collate(tokenizer, max_length: int, preserve_format_suffix: bool = False):
    format_prefix_ids = tokenizer(" " + FORMAT_PREFIX, add_special_tokens=False)["input_ids"]
    format_suffix_ids = tokenizer(" " + FORMAT_SUFFIX, add_special_tokens=False)["input_ids"]

    def collate(batch: list[tuple[str, str]]) -> dict[str, torch.Tensor]:
        input_rows, label_rows = [], []
        for prompt, answer in batch:
            prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            answer_ids = tokenizer(" " + answer, add_special_tokens=False)["input_ids"]
            answer_budget = max(1, max_length // 2 - 1)
            if preserve_format_suffix and len(answer_ids) > answer_budget:
                body_budget = max(0, answer_budget - len(format_prefix_ids) - len(format_suffix_ids))
                answer_ids = (
                    format_prefix_ids
                    + answer_ids[len(format_prefix_ids) : len(format_prefix_ids) + body_budget]
                    + format_suffix_ids
                )
            else:
                answer_ids = answer_ids[:answer_budget]
            answer_ids = answer_ids + [tokenizer.eos_token_id]
            prompt_budget = max(1, max_length - len(answer_ids))
            prompt_ids = prompt_ids[-prompt_budget:]
            input_ids = prompt_ids + answer_ids
            labels = [-100] * len(prompt_ids) + answer_ids
            input_rows.append(input_ids)
            label_rows.append(labels)

        width = max(map(len, input_rows))
        padded_inputs, padded_labels, masks = [], [], []
        for input_ids, labels in zip(input_rows, label_rows, strict=True):
            padding = width - len(input_ids)
            padded_inputs.append(input_ids + [tokenizer.pad_token_id] * padding)
            padded_labels.append(labels + [-100] * padding)
            masks.append([1] * len(input_ids) + [0] * padding)
        return {
            "input_ids": torch.tensor(padded_inputs, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
            "labels": torch.tensor(padded_labels, dtype=torch.long),
        }

    return collate


def build_model_and_tokenizer(adapter_dir: Path | None = None, trainable: bool = True):
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL)
    base_model.config.pad_token_id = tokenizer.eos_token_id
    if adapter_dir is not None and (adapter_dir / "adapter_config.json").is_file():
        model = PeftModel.from_pretrained(base_model, str(adapter_dir), is_trainable=trainable)
    else:
        config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=["c_attn", "c_proj"],
            fan_in_fan_out=True,
        )
        model = get_peft_model(base_model, config)
    return model, tokenizer


def supervised_fine_tuning(model, tokenizer, train_rows, test_rows, args, device):
    """Module 9 SFT stage: train only on the highest-ranked Nectar answer."""
    train_data, test_data = NectarPairs(train_rows), NectarPairs(test_rows)
    collate = make_collate(tokenizer, args.max_length)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    test_loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.sft_learning_rate,
    )
    model.to(device)
    for epoch in range(args.sft_epochs):
        model.train()
        total = 0.0
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach())
        print(f"SFT epoch {epoch + 1}: train loss={total / max(1, len(train_loader)):.4f}")

    model.eval()
    with torch.no_grad():
        losses = []
        for batch in test_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            losses.append(float(model(**batch).loss))
    if losses:
        print(f"SFT held-out loss={sum(losses) / len(losses):.4f} ({len(test_data)} examples)")


def format_supervised_fine_tuning(model, tokenizer, train_rows, args, device):
    """Teach the selected response format before optimizing it with REINFORCE."""
    examples = []
    for source_prompt, answer in NectarPairs(train_rows).examples:
        question = nectar_question(source_prompt)
        answer = " ".join(answer.split())
        target = f"{FORMAT_PREFIX} {answer} {FORMAT_SUFFIX}"
        examples.append((format_prompt(question), target))
    if not examples:
        raise RuntimeError("No ranked Nectar answers were available for format warm-start training.")

    collate = make_collate(tokenizer, args.max_length, preserve_format_suffix=True)
    loader = DataLoader(
        examples,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
    )
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.format_sft_learning_rate,
    )
    for epoch in range(args.format_sft_epochs):
        model.train()
        total = 0.0
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach())
        print(
            f"Format SFT epoch {epoch + 1}: "
            f"train loss={total / max(1, len(loader)):.4f} ({len(examples)} examples)"
        )


def reinforce_format(model, tokenizer, rows, args, device):
    """Module 11 REINFORCE stage: reward sampled completions by format."""
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.rl_learning_rate,
    )
    prompts = [str(row.get("prompt", "")).strip() for row in rows if row.get("prompt")]
    if not prompts:
        raise RuntimeError("Nectar did not provide any non-empty prompts for RL episodes.")

    baseline = 0.0
    model.train()
    for episode in range(args.rl_episodes):
        source_prompt = random.choice(prompts)
        question = nectar_question(source_prompt)
        prompt = format_prompt(question)
        encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=800).to(device)
        with torch.no_grad():
            sampled = model.generate(
                **encoded,
                max_new_tokens=args.rl_max_new_tokens,
                do_sample=True,
                temperature=0.9,
                top_p=0.95,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        prompt_length = encoded["input_ids"].shape[1]
        completion_ids = sampled[:, prompt_length:]
        if completion_ids.numel() == 0:
            print(f"RL episode {episode + 1}: model sampled EOS before producing a completion; skipped")
            continue
        completion = tokenizer.decode(completion_ids[0], skip_special_tokens=True).strip()
        reward = format_reward(completion)

        # Re-score the sampled actions with gradients, as in REINFORCE.
        logits = model(input_ids=sampled, attention_mask=torch.ones_like(sampled)).logits
        action_logits = logits[:, prompt_length - 1 : -1, :]
        action_log_probs = torch.log_softmax(action_logits, dim=-1)
        selected = action_log_probs.gather(-1, completion_ids.unsqueeze(-1)).squeeze(-1)
        advantage = reward - baseline
        # REINFORCE uses the sum of log probabilities along the sampled trajectory.
        loss = -(selected.sum() * advantage)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        baseline = 0.95 * baseline + 0.05 * reward

        if (episode + 1) % max(1, args.log_every) == 0 or episode == 0:
            print(
                f"RL episode {episode + 1}/{args.rl_episodes}: "
                f"reward={reward:.1f}, baseline={baseline:.3f}, "
                f"format_valid={reward == 1.0}, loss={float(loss.detach()):.4f}"
            )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-samples", type=int, default=256, help="Nectar examples to stream for SFT and RL")
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--sft-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--sft-learning-rate", type=float, default=2e-4)
    parser.add_argument("--format-sft-epochs", type=int, default=2)
    parser.add_argument("--format-sft-learning-rate", type=float, default=1e-4)
    parser.add_argument("--rl-episodes", type=int, default=100)
    parser.add_argument("--rl-max-new-tokens", type=int, default=48)
    parser.add_argument("--rl-learning-rate", type=float, default=5e-5)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=ADAPTER_DIR)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.max_samples < 2:
        raise SystemExit("--max-samples must be at least 2 to create train and test loaders.")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    print(f"Device: {device}; base model: {BASE_MODEL}; Nectar rows: {args.max_samples}")

    train_rows, test_rows = load_nectar(args.max_samples, args.test_fraction, args.seed)
    model, tokenizer = build_model_and_tokenizer()
    supervised_fine_tuning(model, tokenizer, train_rows, test_rows, args, device)
    format_supervised_fine_tuning(model, tokenizer, train_rows, args, device)
    reinforce_format(model, tokenizer, train_rows, args, device)

    # Validate that the trained policy itself emits the requested markers before saving it.
    model.eval()
    validation_questions = [
        "What is reinforcement learning?",
        "Why do organizations define business terms?",
        "What is a neural network?",
        "How can a model learn from feedback?",
    ]
    valid_count = 0
    for question in validation_questions:
        prompt = format_prompt(question)
        encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=800).to(device)
        with torch.no_grad():
            output = model.generate(
                **encoded,
                max_new_tokens=96,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        text = tokenizer.decode(output[0, encoded["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        valid = format_reward(text) == 1.0
        valid_count += int(valid)
        print(f"Format validation: valid={valid}; completion={text!r}")
    print(f"Greedy format validation: {valid_count}/{len(validation_questions)}")
    if valid_count < len(validation_questions):
        raise RuntimeError("The trained policy failed greedy response-format validation.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved final SFT + RL LoRA policy to {args.output_dir}")
    print(
        f"RL reward: +1 for both required markers; partial credit for either one; "
        f"-0.1 when neither is present. Required ending: '{FORMAT_SUFFIX}'"
    )


if __name__ == "__main__":
    main()
