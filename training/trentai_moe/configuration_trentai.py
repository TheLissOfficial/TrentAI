"""Hugging Face configuration metadata for TrentAI-3B-MoE."""
from transformers import PretrainedConfig


class TrentAIConfig(PretrainedConfig):
    model_type = "trentai_moe"

    def __init__(
        self,
        vocab_size=32768,
        hidden_size=2048,
        intermediate_size=3456,
        num_hidden_layers=24,
        num_attention_heads=16,
        num_key_value_heads=4,
        num_experts=5,
        num_experts_per_tok=2,
        max_position_embeddings=4096,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        router_aux_loss_coef=0.01,
        tie_word_embeddings=True,
        **kwargs,
    ):
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.rms_norm_eps = rms_norm_eps
        self.router_aux_loss_coef = router_aux_loss_coef
