"""Lazy GPT-2 + LoRA policy loading and formatted question answering."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import torch

BASE_MODEL = "openai-community/gpt2"
ADAPTER_DIR = Path(__file__).resolve().parents[1] / "models" / "gpt2_format_lora"
FORMAT_PREFIX = "Answer:"
FORMAT_SUFFIX = "Let me know if you have any other questions."


def format_reward(text: str) -> float:
    """Module 11-style reward with partial credit to reduce sparse feedback."""
    normalized = text.strip()
    starts_correctly = normalized.startswith(FORMAT_PREFIX)
    ends_correctly = normalized.endswith(FORMAT_SUFFIX)
    if starts_correctly and ends_correctly:
        return 1.0
    return (0.2 if starts_correctly else 0.0) + (0.8 if ends_correctly else 0.0) - 0.1


def format_valid(text: str) -> bool:
    normalized = text.strip()
    return normalized.startswith(FORMAT_PREFIX) and normalized.endswith(FORMAT_SUFFIX)


def format_prompt(question: str) -> str:
    instruction = (
        f"Question: {question.strip()}\n\n"
        f"Follow this format: begin with '{FORMAT_PREFIX}' and end with "
        f"'{FORMAT_SUFFIX}'.\n\nAssistant:"
    )
    return instruction


class GPT2FormatPolicy:
    def __init__(self, adapter_dir: Path = ADAPTER_DIR):
        if not (adapter_dir / "adapter_config.json").is_file():
            raise FileNotFoundError(
                "The fine-tuned GPT-2 adapter is missing. Run "
                "`uv run python train_assignment5.py` before starting the API."
            )

        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        )
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        base = AutoModelForCausalLM.from_pretrained(BASE_MODEL)
        self.model = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=False)
        self.model.to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def generate(self, question: str, max_new_tokens: int = 96) -> str:
        inputs = self.tokenizer(
            format_prompt(question),
            return_tensors="pt",
            truncation=True,
            max_length=900,
        ).to(self.device)
        generated = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=self.tokenizer.eos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        completion = generated[0, inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(completion, skip_special_tokens=True).strip()


@lru_cache(maxsize=1)
def get_llm_policy() -> GPT2FormatPolicy:
    return GPT2FormatPolicy()
