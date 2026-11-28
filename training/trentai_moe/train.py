"""Minimal causal-LM trainer for smoke tests and small experiments."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from tokenizers import Tokenizer

from modeling_trentai import TrentAIMoEForCausalLM


def load_examples(path: Path, tokenizer: Tokenizer, seq_len: int):
    tokens = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            text = row.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"{path}:{line_no}: expected a non-empty 'text' field")
            tokens.extend(tokenizer.encode(text).ids)
    if len(tokens) < seq_len + 1:
        raise ValueError(f"Need at least {seq_len + 1} tokens; found {len(tokens)}")
    return torch.tensor(tokens, dtype=torch.long)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--sequence-length", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.steps < 1 or args.batch_size < 1 or args.sequence_length < 1:
        parser.error("steps, batch-size and sequence-length must be positive")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.sequence_length > config["max_position_embeddings"]:
        parser.error("sequence length exceeds max_position_embeddings")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    ids = load_examples(args.data, tokenizer, args.sequence_length)
    model = TrentAIMoEForCausalLM(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    model.train()

    for step in range(1, args.steps + 1):
        starts = torch.randint(0, len(ids) - args.sequence_length, (args.batch_size,))
        batch = torch.stack([ids[s:s + args.sequence_length + 1] for s in starts]).to(device)
        input_ids, labels = batch[:, :-1], batch[:, 1:]
        result = model(input_ids, labels=labels)
        optimizer.zero_grad(set_to_none=True)
        result["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 10 == 0:
            print(f"step={step} loss={result['loss'].item():.4f}")

    model.save_pretrained(args.output)
    print(f"Saved checkpoint to {args.output} on {device}")


if __name__ == "__main__":
    main()
