"""Adèstra 'n model caracter-par-caracter dal zèro, co' sol PyTorch: senzà API, senzà GPU.

El model l'è 'n transformer picoło (GPT da scratch) che 'l impara el dialeto trentino dal corpus
de le conversazioni in ``data/``. Cor el CPU el cor en pochi menuti.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_DATA = Path(__file__).parent / "data" / "bepi_dialect.jsonl"
DEFAULT_DATA_DIR = Path(__file__).parent / "data"
DEFAULT_OUT = Path(__file__).parent / "checkpoints" / "scratch"

DEFAULTS = {
    "n_layer": 4,
    "n_head": 4,
    "n_embd": 128,
    "block_size": 256,
    "dropout": 0.1,
}


def load_corpus(path: Path, repeat: int = 1) -> str:
    """Tute le conversazioni del dataset, 'na sota l'altra, en testo pi."""
    blocks = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        conversation = json.loads(line)["messages"]
        rendered = "\n".join(
            f"{'Utente' if message['role'] == 'user' else 'El Bepi'}: {message['content']}"
            for message in conversation
        )
        blocks.append(rendered)
    return "\n\n".join(blocks * repeat) + "\n"


def load_data_corpus(
    data_dir: Path,
    persona_repeat: int,
    include_generated_dictionary: bool = False,
) -> str:
    """Carica conversazioni curate; el dataset sintetico del dizionario l'è escluso de default."""
    parts = []
    files = sorted(data_dir.glob("*.jsonl"))
    for path in files:
        if path.name == "vocabolario_1904.jsonl" and not include_generated_dictionary:
            print(
                f"skip: {path.name} (dataset sintetico generà da template; "
                "no l'è dialogo naturale)"
            )
            continue
        repeat = persona_repeat if "bepi" in path.name else 1
        parts.append(load_corpus(path, repeat))
        print(f"data: {path.name} (x{repeat})")
    if not parts:
        raise ValueError(
            f"No conversation datasets found in {data_dir}. "
            "Add curated JSONL conversations before training."
        )
    return "\n".join(parts)


class Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = nn.MultiheadAttention(n_embd, n_head, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ff = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )
        self.block_size = block_size
        mask = torch.triu(torch.ones(block_size, block_size, dtype=torch.bool), diagonal=1)
        self.register_buffer("mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        attn, _ = self.attn(h, h, h, attn_mask=self.mask[: x.size(1), : x.size(1)], need_weights=False)
        x = x + attn
        return x + self.ff(self.ln2(x))


class CharGPT(nn.Module):
    def __init__(self, vocab_size: int, **config) -> None:
        super().__init__()
        self.config = {**DEFAULTS, **config}
        n_embd, block_size = self.config["n_embd"], self.config["block_size"]
        self.tokens = nn.Embedding(vocab_size, n_embd)
        self.positions = nn.Embedding(block_size, n_embd)
        self.blocks = nn.ModuleList(
            Block(n_embd, self.config["n_head"], block_size, self.config["dropout"])
            for _ in range(self.config["n_layer"])
        )
        self.ln = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size)
        self.block_size = block_size

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        positions = torch.arange(idx.size(1), device=idx.device)
        x = self.tokens(idx) + self.positions(positions)[None, :, :]
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln(x))
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 0.9, top_k: int = 40) -> torch.Tensor:
        for _ in range(max_new_tokens):
            context = idx[:, -self.block_size :]
            logits, _ = self(context)
            logits = logits[:, -1, :] / max(temperature, 1e-6)
            if top_k is not None:
                values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < values[:, [-1]]] = -float("inf")
            probabilities = F.softmax(logits, dim=-1)
            idx = torch.cat([idx, torch.multinomial(probabilities, 1)], dim=1)
        return idx


def get_batch(data: torch.Tensor, block_size: int, batch_size: int, device: str):
    starts = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[start : start + block_size] for start in starts])
    y = torch.stack([data[start + 1 : start + block_size + 1] for start in starts])
    return x.to(device), y.to(device)


def main() -> None:
    parser = argparse.ArgumentParser(description="Adèstra el model caracter 'dal zèro'")
    parser.add_argument("--data", type=Path, default=None, help="file singolo; senzà, 'l dòpra tuti i *.jsonl nt' data/")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--persona-repeat", type=int, default=4)
    parser.add_argument(
        "--include-generated-dictionary",
        action="store_true",
        help="include vocabolario_1904.jsonl (synthetic dictionary templates; not natural dialogue)",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("overrides", nargs="*", help="config: n_layer=6 n_embd=192 ...")
    args = parser.parse_args()

    overrides = dict(piece.split("=", 1) for piece in args.overrides)
    config = {key: int(value) if key != "dropout" else float(value) for key, value in overrides.items()}

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    text = (
        load_corpus(args.data, 1)
        if args.data
        else load_data_corpus(
            args.data_dir,
            args.persona_repeat,
            include_generated_dictionary=args.include_generated_dictionary,
        )
    )
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)

    n = int(0.95 * len(data))
    train_data, val_data = data[:n], data[n:]

    model = CharGPT(len(chars), **config).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    print(f"corpus: {len(data):,} caratteri, vocabolario: {len(chars)}, parametri: {parameters:,}, device: {device}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    @torch.no_grad()
    def evaluate() -> float:
        model.eval()
        losses = []
        for source in (train_data, val_data):
            batch_losses = [
                model(*get_batch(source, model.block_size, args.batch_size, device))[1].item()
                for _ in range(10)
            ]
            losses.append(sum(batch_losses) / len(batch_losses))
        model.train()
        return losses[0], losses[1]

    for step in range(1, args.steps + 1):
        x, y = get_batch(train_data, model.block_size, args.batch_size, device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % args.eval_every == 0 or step == args.steps:
            train_loss, val_loss = evaluate()
            print(f"passo {step:5d} · loss de adèstramnto {train_loss:.3f} · loss de validazion {val_loss:.3f}")

    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "chars": chars,
            "config": model.config,
        },
        args.out / "model.pt",
    )
    print(f"model salvà in {args.out / 'model.pt'}")
    return sys.exit(0)


if __name__ == "__main__":
    main()
