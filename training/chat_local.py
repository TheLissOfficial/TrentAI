"""Ciaolà co' el model adèstrà: da terminale, senzà API e senzà servì.

- Model "scratch": ``python training/chat_local.py --checkpoint training/checkpoints/scratch``
- Model HF fine-tunà (LoRA): ``python training/chat_local.py --hf training/out/lora``
"""

import argparse
import importlib.util
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_persona() -> str:
    spec = importlib.util.spec_from_file_location(
        "bepi_persona", REPO_ROOT / "apps" / "api" / "src" / "api" / "bepi" / "persona.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_system_prompt(None)


def load_scratch(checkpoint_dir: Path, device: str):
    checkpoint = torch.load(checkpoint_dir / "model.pt", map_location=device, weights_only=False)
    from train_scratch import CharGPT

    model = CharGPT(len(checkpoint["chars"]), **checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint["chars"]


def render(messages: list[dict]) -> str:
    return "\n\n".join(
        f"{'Utente' if message['role'] == 'user' else 'El Bepi'}: {message['content']}"
        for message in messages
    )


def reply_scratch(model, chars: list[str], messages: list[dict], device: str, max_new: int) -> str:
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    start = [stoi[ch] for ch in render(messages) if ch in stoi]
    idx = torch.tensor([start], dtype=torch.long, device=device)
    with torch.no_grad():
        out = model.generate(idx, max_new_tokens=max_new, temperature=0.85, top_k=40)[0].tolist()
    text = "".join(itos[i] for i in out[len(start) :])
    stop = text.find("\nUtente")
    return text[: stop if stop != -1 else None].strip()


def reply_hf(model_dir: Path, persona: str, messages: list[dict]) -> str:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir).eval()
    prompt = tokenizer.apply_chat_template(
        [{"role": "system", "content": persona}, *messages],
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=200, do_sample=True, temperature=0.8, top_p=0.95)
    return tokenizer.decode(output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ciaolà co' El Bepi, model locàl")
    parser.add_argument("--checkpoint", type=Path, default=Path(__file__).parent / "checkpoints" / "scratch")
    parser.add_argument("--hf", type=Path, help="carteła de 'n model HF fine-tunà (LoRA)")
    parser.add_argument("--max-new", type=int, default=300)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    persona = load_persona()
    history: list[dict] = []

    if args.hf is not None:
        while True:
            try:
                question = input("Tù: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not question:
                continue
            history.append({"role": "user", "content": question})
            answer = reply_hf(args.hf, persona, history)
            print(f"El Bepi: {answer}\n")
            history.append({"role": "assistant", "content": answer})
        return

    model, chars = load_scratch(args.checkpoint, device)
    print(f"Model caricà da {args.checkpoint} (device: {device}). Ciaolà! 'Sbèrta' par serar.\n")
    while True:
        try:
            question = input("Tù: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question or question.lower() in {"sbèrta", "sberla", "exit", "quit"}:
            break
        history.append({"role": "user", "content": question})
        answer = reply_scratch(model, chars, history, device, args.max_new)
        print(f"El Bepi: {answer}\n")
        history.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    sys.exit(main())
