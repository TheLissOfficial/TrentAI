"""Original TrentAI sparse-MoE decoder-only language model (PyTorch)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.float().pow(2).mean(-1, keepdim=True)
        return (x * torch.rsqrt(variance + self.eps).to(x.dtype)) * self.weight


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(q: torch.Tensor, k: torch.Tensor, theta: float):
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
        hidden = config["hidden_size"]
        self.n_heads = config["num_attention_heads"]
        self.n_kv_heads = config["num_key_value_heads"]
        self.head_dim = hidden // self.n_heads
        if hidden % self.n_heads or self.n_heads % self.n_kv_heads:
            raise ValueError("hidden_size must divide by attention heads and query heads by KV heads")
        self.theta = config["rope_theta"]
        self.q_proj = nn.Linear(hidden, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq, hidden = x.shape
        q = self.q_proj(x).view(batch, seq, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, k, self.theta)
        repeats = self.n_heads // self.n_kv_heads
        k = k.repeat_interleave(repeats, dim=1)
        v = v.repeat_interleave(repeats, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).contiguous().view(batch, seq, hidden))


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
        hidden = config["hidden_size"]
        self.num_experts = config["num_experts"]
        self.top_k = config["num_experts_per_tok"]
        if not 1 <= self.top_k <= self.num_experts:
            raise ValueError("num_experts_per_tok must be between 1 and num_experts")
        self.router = nn.Linear(hidden, self.num_experts, bias=False)
        self.experts = nn.ModuleList([
            SwiGLU(hidden, config["intermediate_size"]) for _ in range(self.num_experts)
        ])

    def forward(self, x: torch.Tensor):
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        probs = self.router(flat).float().softmax(dim=-1)
        weights, indices = torch.topk(probs, self.top_k, dim=-1)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        output = torch.zeros_like(flat)
        for expert_id, expert in enumerate(self.experts):
            token_idx, slot_idx = torch.where(indices == expert_id)
            if token_idx.numel() == 0:
                continue
            expert_out = expert(flat.index_select(0, token_idx))
            weighted = expert_out * weights[token_idx, slot_idx].to(expert_out.dtype).unsqueeze(-1)
            output.index_add_(0, token_idx, weighted)
        assignment = F.one_hot(indices, self.num_experts).float().mean(dim=(0, 1))
        importance = probs.mean(dim=0)
        aux_loss = self.num_experts * torch.sum(assignment * importance)
        return output.view(shape), aux_loss


class DecoderLayer(nn.Module):
    def __init__(self, config: dict[str, Any]):
        super().__init__()
        hidden = config["hidden_size"]
        self.input_norm = RMSNorm(hidden, config["rms_norm_eps"])
        self.self_attn = GroupedQueryAttention(config)
        self.post_attn_norm = RMSNorm(hidden, config["rms_norm_eps"])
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
        hidden = config["hidden_size"]
        self.embed_tokens = nn.Embedding(config["vocab_size"], hidden)
        self.layers = nn.ModuleList([DecoderLayer(config) for _ in range(config["num_hidden_layers"])])
        self.norm = RMSNorm(hidden, config["rms_norm_eps"])
        self.lm_head = nn.Linear(hidden, config["vocab_size"], bias=False)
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
            if labels.shape != input_ids.shape:
                raise ValueError("labels must have the same shape as input_ids; pass shifted targets")
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)).float(),
                labels.reshape(-1),
                ignore_index=-100,
            )
            if aux_losses:
                loss = loss + self.router_aux_loss_coef * torch.stack(aux_losses).mean()
        return {"logits": logits, "loss": loss}

    def save_pretrained(self, output_dir: str | Path):
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        (output / "config.json").write_text(json.dumps(self.config, indent=2) + "\n", encoding="utf-8")
        state = {key: value.detach().cpu().contiguous() for key, value in self.state_dict().items()}
        save_file(state, str(output / "model.safetensors"))

    @classmethod
    def from_pretrained(cls, model_dir: str | Path, map_location: str = "cpu"):
        model_dir = Path(model_dir)
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        model = cls(config)
        state = load_file(str(model_dir / "model.safetensors"), device=map_location)
        model.load_state_dict(state)
        return model
