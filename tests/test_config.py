"""
Sanity checks for ModelConfig and TrainConfig.

These tests guard against silent misconfiguration that would corrupt a
training run — wrong GQA ratios, non-integer head dimensions, etc.
They must pass on every fresh checkout before any training begins.
"""

import pytest
from alm.config import ModelConfig, TrainConfig


@pytest.fixture
def model_cfg():
    return ModelConfig()


@pytest.fixture
def train_cfg():
    return TrainConfig()


class TestModelConfig:
    def test_head_dim_is_integer(self, model_cfg):
        """d_model must be evenly divisible by n_heads."""
        assert model_cfg.d_model % model_cfg.n_heads == 0

    def test_kv_heads_le_q_heads(self, model_cfg):
        """GQA requires n_kv_heads ≤ n_heads."""
        assert model_cfg.n_kv_heads <= model_cfg.n_heads

    def test_q_heads_divisible_by_kv_heads(self, model_cfg):
        """Each KV head must serve an equal number of Q-heads."""
        assert model_cfg.n_heads % model_cfg.n_kv_heads == 0

    def test_approximate_param_count(self, model_cfg):
        """
        Verify the config targets ~50M parameters.

        Uses the exact formula from config.py's class docstring:
          embedding   = vocab_size × d_model
          per_layer   = attn + ffn
          total       = embedding + n_layers × per_layer
        """
        head_dim = model_cfg.d_model // model_cfg.n_heads

        # Attention (GQA, no bias)
        attn = (
            model_cfg.d_model * model_cfg.d_model          # Q
            + model_cfg.d_model * model_cfg.n_kv_heads * head_dim  # K
            + model_cfg.d_model * model_cfg.n_kv_heads * head_dim  # V
            + model_cfg.d_model * model_cfg.d_model         # O
        )

        # SwiGLU FFN (gate + up + down, no bias)
        ffn = 3 * model_cfg.d_model * model_cfg.d_ff

        embedding = model_cfg.vocab_size * model_cfg.d_model
        total = embedding + model_cfg.n_layers * (attn + ffn)

        # Expect within ±20% of 50M (tight enough to catch config typos)
        assert 40_000_000 <= total <= 60_000_000, (
            f"Unexpected param count: {total:,}. "
            "Check d_model, n_layers, n_heads, n_kv_heads, d_ff, vocab_size."
        )


class TestTrainConfig:
    def test_lr_is_positive(self, train_cfg):
        assert train_cfg.lr > 0

    def test_warmup_lt_max_steps(self, train_cfg):
        assert train_cfg.warmup_steps < train_cfg.max_steps

    def test_checkpoint_le_max_steps(self, train_cfg):
        assert train_cfg.checkpoint_every <= train_cfg.max_steps
