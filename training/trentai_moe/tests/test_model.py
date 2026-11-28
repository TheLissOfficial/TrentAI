import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modeling_trentai import TrentAIMoEForCausalLM


def tiny_config():
    return {
        "vocab_size": 128,
        "hidden_size": 32,
        "intermediate_size": 48,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_experts": 3,
        "num_experts_per_tok": 2,
        "max_position_embeddings": 64,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6,
        "initializer_range": 0.02,
        "tie_word_embeddings": True,
        "router_aux_loss_coef": 0.01,
    }


def test_forward_and_backward():
    model = TrentAIMoEForCausalLM(tiny_config())
    tokens = torch.randint(0, 128, (2, 12))
    result = model(tokens, labels=tokens)
    assert result["logits"].shape == (2, 12, 128)
    assert result["loss"] is not None
    result["loss"].backward()
    assert model.layers[0].moe.router.weight.grad is not None


def test_causal_targets_use_shifted_tokens():
    model = TrentAIMoEForCausalLM(tiny_config())
    sequence = torch.randint(0, 128, (2, 13))
    result = model(sequence[:, :-1], labels=sequence[:, 1:])
    assert result["loss"] is not None


def test_rejects_misaligned_labels():
    model = TrentAIMoEForCausalLM(tiny_config())
    tokens = torch.randint(0, 128, (2, 12))
    with pytest.raises(ValueError, match="same shape"):
        model(tokens[:, :-1], labels=tokens)


def test_safetensors_checkpoint_round_trip(tmp_path):
    model = TrentAIMoEForCausalLM(tiny_config())
    model.save_pretrained(tmp_path)
    restored = TrentAIMoEForCausalLM.from_pretrained(tmp_path)
    tokens = torch.randint(0, 128, (2, 8))
    with torch.no_grad():
        expected = model(tokens)["logits"]
        actual = restored(tokens)["logits"]
    torch.testing.assert_close(actual, expected)


def test_top_two_experts_configured():
    model = TrentAIMoEForCausalLM(tiny_config())
    assert model.layers[0].moe.top_k == 2
