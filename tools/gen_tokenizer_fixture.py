#!/usr/bin/env python3
"""Generate and verify tokenizer ground-truth fixture from Muse-Spark-Open-816B-A42B/tokenizer.json."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

DEFAULT_MODEL_DIR = Path("$HOME/models/Muse-Spark-Open-816B-A42B")
DEFAULT_FIXTURE = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "tokenizer_ground_truth.json"

TEST_CASES = [
    ("empty", ""),
    ("ascii_simple", "Hello, world!"),
    ("arithmetic", "What is 17 * 23? Answer with just the number."),
    (
        "code_python",
        "def is_palindrome(s: str) -> bool:\n    clean = ''.join(c.lower() for c in s if c.isalnum())\n    return clean == clean[::-1]\n",
    ),
    ("unicode_math_cjk", "∑ α_i ≈ 3.14159 — 你好世界 🚀"),
    (
        "chat_template_prompt",
        "<|begin_of_text|><|start|>system<|message|>You are helpful.<|eot|><|start|>user<|message|>Hi<|eot|><|start|>assistant",
    ),
    (
        "multimodal_tokens",
        "<|start|>user<|message|><|patch|><|patch|><|audio|><|video|>Describe.<|eot|>",
    ),
    (
        "tool_call_xml",
        "<atem:function_calls><atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">Tokyo</atem:parameter></atem:invoke></atem:function_calls>",
    ),
]

SPECIAL_TOKENS = {
    "<|begin_of_text|>": 200000,
    "<|end_of_text|>": 200001,
    "<|eom|>": 200007,
    "<|eot|>": 200008,
    "<|finetune_right_pad|>": 200018,
    "<|start|>": 200022,
    "<|audio|>": 200038,
    "<|video|>": 200091,
    "<|patch|>": 200092,
}


def build_fixture(model_dir: Path = DEFAULT_MODEL_DIR) -> dict[str, Any]:
    tok_path = model_dir / "tokenizer.json"
    tok = Tokenizer.from_file(str(tok_path))

    special_ids = {}
    for sym, expected_id in SPECIAL_TOKENS.items():
        actual = tok.token_to_id(sym)
        if actual != expected_id:
            raise ValueError(f"Special token {sym!r} expected id {expected_id}, got {actual}")
        special_ids[sym] = actual

    cases = []
    for name, text in TEST_CASES:
        enc = tok.encode(text, add_special_tokens=False)
        decoded = tok.decode(enc.ids, skip_special_tokens=False)
        cases.append(
            {
                "name": name,
                "text": text,
                "ids": list(enc.ids),
                "tokens": list(enc.tokens),
                "roundtrip_decode": decoded,
            }
        )

    return {
        "model": model_dir.name,
        "vocab_size": tok.get_vocab_size(),
        "special_tokens": special_ids,
        "cases": cases,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate tokenizer ground-truth JSON fixture")
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--out", type=Path, default=DEFAULT_FIXTURE)
    args = ap.parse_args()

    fixture = build_fixture(args.model_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(fixture, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} ({len(fixture['cases'])} cases, vocab_size={fixture['vocab_size']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
