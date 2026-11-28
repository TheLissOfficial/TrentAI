"""Original TrentAI sparse-MoE decoder-only language model (PyTorch)."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.float().pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps).to(dtype=x.dtype)
        return x * self.weight


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(q: torch.Tensor, k: torch.Tensor, theta: float):
    # q/k: [batch, heads, sequence, head_dim]
    dim = q.shape[-1]
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, device=q.device).float() / dim))
    positions = torch.arange(q.shape[-2], device=q.device).float()
    freqs = torch.outer(positions, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().to(q.dtype)[None, None, :, :]
    sin = emb.sin().to(q.dtype)[None, None, :, :]
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


class GroupedQueryAttention(nn.Module):
    def __init__(self, config: dict[str, Any]):
        super().__init__()
        h = config["hidden_size"]
        self.n_heads = config["num_attention_heads"]
        self.n_kv_heads = config["num_key_value_heads"]
        self.head_dim = h // self.n_heads
        if h % self.n_heads or self.n_heads % self.n_kv_heads:
            raise ValueError("hidden_size must divide by attention heads and query heads by KV heads")
        self.theta = config["rope_theta"]
        self.q_proj = nn.Linear(h, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(h, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(h, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(h, h, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, h = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, k, self.theta)
        repeats = self.n_heads // self.n_kv_heads
        k = k.repeat_interleave(repeats, dim=1)
        v = v.repeat_interleave(repeats, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(y.transpose(1, 2).contiguous().view(b, t, h))


class SwiGLU(nn.Module):
    def __init__(self, hidden: int, intermediate: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class SparseMoE(nn.Module):
    def __init__(self, config: dict[str, Any]):
        super().__init__()
        h = config["hidden_size"]
        self.num_experts = config["num_experts"]
        self.top_k = config["num_experts_per_tok"]
        self.router = nn.Linear(h, self.num_experts, bias=False)
        self.experts = nn.ModuleList([
            SwiGLU(h, config["intermediate_size"]) for _ in range(self.num_experts)
        ])
        self.aux_loss = torch.tensor(0.0)

    def forward(self, x: torch.Tensor):
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        logits = self.router(flat).float()
        probs = logits.softmax(dim=-1)
        weights, indices = torch.topk(probs, self.top_k, dim=-1)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        output = torch.zeros_like(flat)
        # Dispatch only tokens selected for each expert; this reference path favors clarity.
        for expert_id, expert in enumerate(self.experts):
            token_idx, slot_idx = torch.where(indices == expert_id)
            if token_idx.numel() == 0:
                continue
            expert_out = expert(flat.index_select(0, token_idx))
            weighted = expert_out * weights[token_idx, slot_idx].to(expert_out.dtype).unsqueeze(-1)
            output.index_add_(0, token_idx, weighted)
        # Switch-style balancing term, retained for the trainer.
        assignment = F.one_hot(indices, self.num_experts).float().mean(dim=(0, 1))
        importance = probs.mean(dim=0)
        self.aux_loss = self.num_experts * torch.sum(assignment * importance)
        return output.view(shape), self.aux_loss


class DecoderLayer(nn.Module):
    def __init__(self, config: dict[str, Any]):
        super().__init__()
        h = config["hidden_size"]
        self.input_norm = RMSNorm(h, config["rms_norm_eps"])
        self.self_attn = GroupedQueryAttention(config)
        self.post_attn_norm = RMSNorm(h, config["rms_norm_eps"])
        self.moe = SparseMoE(config)

    def forward(self, x: torch.Tensor):
        x = x + self.self_attn(self.input_norm(x))
        moe_out, aux = self.moe(self.post_attn_norm(x))
        return x + moe_out, aux


class TrentAIMoEForCausalLM(nn.Module):
    def __init__(self, config: dict[str, Any] | str | Path):
        super().__init__()
        if isinstance(config, (str, Path)):
            config = json.loads(Path(config).read_text(encoding="utf-8"))
        self.config = config
        h = config["hidden_size"]
        self.embed_tokens = nn.Embedding(config["vocab_size"], h)
        self.layers = nn.ModuleList([DecoderLayer(config) for _ in range(config["num_hidden_layers"])])
        self.norm = RMSNorm(h, config["rms_norm_eps"])
        self.lm_head = nn.Linear(h, config["vocab_size"], bias=False)
        if config.get("tie_word_embeddings", True):
            self.lm_head.weight = self.embed_tokens.weight
        self.router_aux_loss_coef = config.get("router_aux_loss_coef", 0.01)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.config["initializer_range"])
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config["initializer_range"])

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None):
        x = self.embed_tokens(input_ids)
        aux_losses = []
        for layer in self.layers:
            x, aux = layer(x)
            aux_losses.append(aux)
        logits = self.lm_head(self.norm(x))
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous().float()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            if aux_losses:
                loss = loss + self.router_aux_loss_coef * torch.stack(aux_losses).mean()
        return {"logits": logits, "loss": loss}

    def save_pretrained(self, output_dir: str | Path):
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        (output / "config.json").write_text(json.dumps(self.config, indent=2) + "\n", encoding="utf-8")
        from safetensors.torch import save_file\n        state = {key: value.detach().cpu().contiguous() for key, value in self.state_dict().items()}\n        save_file(state, str(output / "model.safetensors"))

    @classmethod
    def from_pretrained(cls, model_dir: str | Path, map_location="cpu"):
        model_dir = Path(model_dir)
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        model = cls(config)
        state = torch.load(model_dir / "pytorch_model.bin", map_location=map_location, weights_only=True)
        model.load_state_dict(state)
        return model
