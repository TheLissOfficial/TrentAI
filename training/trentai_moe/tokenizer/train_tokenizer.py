"""Train a fresh BPE tokenizer for TrentAI from authorized local text files."""
from __future__ import annotations

import argparse
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


def iter_text_files(root: Path):
    for path in sorted(root.rglob("*.txt")):
        yield str(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=32768)
    args = parser.parse_args()

    if not args.input_dir.is_dir():
        parser.error(f"Input directory does not exist: {args.input_dir}")
    files = list(iter_text_files(args.input_dir))
    if not files:
        parser.error("No .txt files found in the input directory.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=2,
        special_tokens=["<pad>", "<bos>", "<eos>", "<unk>", "<|system|>",
                        "<|user|>", "<|assistant|>", "<|end|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train(files, trainer)
    tokenizer.save(str(args.output_dir / "tokenizer.json"))
    (args.output_dir / "tokenizer_config.json").write_text(
        '{"tokenizer_class":"PreTrainedTokenizerFast","model_max_length":4096}\n',
        encoding="utf-8",
    )
    (args.output_dir / "special_tokens_map.json").write_text(
        '{"pad_token":"<pad>","bos_token":"<bos>","eos_token":"<eos>","unk_token":"<unk>"}\n',
        encoding="utf-8",
    )
    print(f"Saved tokenizer trained from {len(files)} files to {args.output_dir}")


if __name__ == "__main__":
    main()
