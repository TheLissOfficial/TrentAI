"""Fine-tuning LoRA de 'n model open-source (senzà API Mistral) sul dataset de dialeto.

Cuel che 'l ghe vol: GPU co' almen 8 GB (o tanta pasiensa sol CPU) e ``pip install -r requirements.txt``.

Esempio:
    python training/train_lora.py --model Qwen/Qwen2.5-0.5B-Instruct --out training/out/lora
"""

import argparse
import json
from pathlib import Path

from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_DATA = Path(__file__).parent / "data" / "bepi_dialect.jsonl"


def load_dataset(path: Path, tokenizer, max_length: int) -> Dataset:
    rows = [json.loads(line)["messages"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def tokenize(row):
        prompt = tokenizer.apply_chat_template(row[:-1], tokenize=True)
        full = tokenizer.apply_chat_template(row, tokenize=True)
        labels = [-100] * len(prompt) + full[len(prompt) :]
        return {"input_ids": full[:max_length], "labels": labels[:max_length]}

    return Dataset.from_list(rows).map(tokenize, remove_columns=["messages"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tuning LoRA de El Bepi sul dialeto trentino")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="model HF de partida (picolo par el CPU)")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "out" / "lora")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--merge", action="store_true", help="saldar i pesi LoRA nt el model de base")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype="auto", device_map="auto", trust_remote_code=True
    )
    model = get_peft_model(
        model,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()

    dataset = load_dataset(args.data, tokenizer, args.max_length)

    trainer = Trainer(
        model=model,
        train_dataset=dataset,
        args=TrainingArguments(
            output_dir=str(args.out),
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=8,
            learning_rate=args.learning_rate,
            warmup_ratio=0.05,
            logging_steps=10,
            save_strategy="epoch",
            bf16=False,
            report_to=[],
        ),
        data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8),
    )

    trainer.train()
    trainer.save_model(str(args.out))
    tokenizer.save_pretrained(str(args.out))

    if args.merge:
        model = model.merge_and_unload()
        merged = args.out.parent / f"{args.out.name}-merged"
        model.save_pretrained(str(merged))
        tokenizer.save_pretrained(str(merged))
        print(f"model saldà salvà in {merged}")

    print(f"adattador LoRA salvà in {args.out}: dòlrela co' training/chat_local.py --hf {args.out}")


if __name__ == "__main__":
    main()
