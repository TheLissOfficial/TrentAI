"""Esporta el checkpoint de train_scratch.py en JSON par el browser (GitHub Pages).

    python training/export_js.py --checkpoint training/checkpoints/scratch --out docs/model.json
"""

import argparse
import json
from pathlib import Path

import torch


def to_list(tensor: torch.Tensor) -> list:
    return tensor.detach().float().tolist()


def export(checkpoint_dir: Path, out: Path) -> None:
    checkpoint = torch.load(checkpoint_dir / "model.pt", map_location="cpu", weights_only=False)
    state = checkpoint["state_dict"]
    config = checkpoint["config"]

    weights = {}
    for name, tensor in state.items():
        if name == "mask":
            continue
        weights[name] = to_list(tensor.flatten())

    payload = {
        "config": {
            "n_layer": config["n_layer"],
            "n_head": config["n_head"],
            "n_embd": config["n_embd"],
            "block_size": config["block_size"],
        },
        "chars": checkpoint["chars"],
        "weights": weights,
    }

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    size_mb = out.stat().st_size / 1e6
    print(f"esportà {out} ({size_mb:.1f} MB, {sum(p.numel() for p in state.values()):,} parametri)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path(__file__).parent / "checkpoints" / "scratch")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent.parent / "docs" / "model.json")
    args = parser.parse_args()
    export(args.checkpoint, args.out)
