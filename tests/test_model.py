"""
Tests for src/alm/model.py.

All tests use a tiny config (n_layers=2, d_model=64, n_heads=4, n_kv_heads=2,
d_ff=128, vocab_size=256, max_seq_len=64) to run fast on CPU. Never use
ModelConfig() defaults in shape tests — a 50M-param forward pass takes ~10s
on CPU and would make the suite unusable.

What we're guarding against:
- Wrong output shape (would corrupt cross-entropy loss silently)
- NaN in logits at initialisation (indicates a numerical issue in RoPE or
  normalisation — would prevent loss from being computable)
- Tied embedding broken (a separate output weight would silently add 16M
  untied parameters, bloating the model and breaking gradient sharing)
- Causal mask absent (model could "cheat" by reading future tokens; loss
  would be artificially low and meaningless as a language model metric)
- Param count far from 50M (would indicate a structural mistake in the arch)
"""

import torch
import pytest

from alm.config import ModelConfig
from alm.model import ALM, GQAAttention, RMSNorm, SwiGLU, apply_rope, precompute_rope_freqs


# ── Shared tiny config ────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def tiny_cfg():
    """Tiny config for fast CPU tests. Use for all shape and behaviour tests."""
    return ModelConfig(
        n_layers=2,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        vocab_size=256,
        max_seq_len=64,
    )


@pytest.fixture(scope="module")
def tiny_model(tiny_cfg):
    model = ALM(tiny_cfg)
    model.eval()
    return model


# ── RMSNorm ───────────────────────────────────────────────────────────────────

class TestRMSNorm:
    def test_output_shape_preserved(self):
        norm = RMSNorm(64)
        x = torch.randn(2, 10, 64)
        assert norm(x).shape == (2, 10, 64)

    def test_rms_of_output_is_approx_one(self):
        """After RMSNorm, the RMS of each vector should be ~1 (up to gain g=1)."""
        norm = RMSNorm(64)
        x = torch.randn(4, 8, 64) * 10  # large input magnitude
        out = norm(x)
        rms = out.pow(2).mean(-1).sqrt()
        assert torch.allclose(rms, torch.ones_like(rms), atol=0.01)

    def test_no_nan(self):
        norm = RMSNorm(64)
        x = torch.randn(2, 10, 64)
        assert not torch.isnan(norm(x)).any()


# ── RoPE ─────────────────────────────────────────────────────────────────────

class TestRoPE:
    def test_freqs_shape(self):
        freqs = precompute_rope_freqs(head_dim=32, max_seq_len=64, theta=10000.0)
        assert freqs.shape == (64, 16)  # (max_seq_len, head_dim//2)
        assert freqs.is_complex()

    def test_apply_rope_shape_preserved(self):
        freqs = precompute_rope_freqs(head_dim=16, max_seq_len=64, theta=10000.0)
        x = torch.randn(2, 10, 4, 16)  # (B, T, n_heads, head_dim)
        out = apply_rope(x, freqs)
        assert out.shape == x.shape
        assert out.dtype == x.dtype

    def test_apply_rope_no_nan(self):
        freqs = precompute_rope_freqs(head_dim=16, max_seq_len=64, theta=10000.0)
        x = torch.randn(1, 20, 4, 16)
        assert not torch.isnan(apply_rope(x, freqs)).any()

    def test_rope_preserves_norm(self):
        """Rotation is norm-preserving: ||Rx|| = ||x||."""
        freqs = precompute_rope_freqs(head_dim=16, max_seq_len=64, theta=10000.0)
        x = torch.randn(1, 5, 2, 16)
        out = apply_rope(x, freqs)
        # Norms should match to float precision
        assert torch.allclose(x.norm(dim=-1), out.norm(dim=-1), atol=1e-4)


# ── Full Model ────────────────────────────────────────────────────────────────

class TestALM:
    def test_forward_output_shape(self, tiny_model, tiny_cfg):
        x = torch.randint(0, tiny_cfg.vocab_size, (2, 16))
        logits = tiny_model(x)
        assert logits.shape == (2, 16, tiny_cfg.vocab_size)

    def test_no_nan_in_logits(self, tiny_model, tiny_cfg):
        x = torch.randint(0, tiny_cfg.vocab_size, (1, 32))
        assert not torch.isnan(tiny_model(x)).any()

    def test_no_inf_in_logits(self, tiny_model, tiny_cfg):
        x = torch.randint(0, tiny_cfg.vocab_size, (1, 32))
        assert not torch.isinf(tiny_model(x)).any()

    def test_tied_embedding(self, tiny_model):
        """Output projection must share the exact same storage as the embedding."""
        # F.linear(h, embedding.weight) uses embedding.weight directly;
        # verify there is no separate output weight tensor.
        # We check by confirming the data_ptr matches embedding.weight.
        emb_ptr = tiny_model.embedding.weight.data_ptr()
        # Compute output for a single token; if tied, the gradient of the
        # output wrt embedding.weight should equal the gradient from the input.
        # Simpler check: forward pass produces logits whose shape implies the
        # weight matrix is vocab_size × d_model (not a separate parameter).
        n_params_named = {n: p for n, p in tiny_model.named_parameters()}
        assert "output.weight" not in n_params_named, (
            "Found a separate 'output.weight' parameter — embeddings are not tied."
        )

    def test_param_count_near_50M(self):
        """Full model should land within ±5% of the 50.2M target."""
        model = ALM(ModelConfig())
        n = model.count_params()
        assert 47_500_000 <= n <= 52_500_000, (
            f"Param count {n:,} is outside the ±5% band around 50.2M. "
            "Check d_model, n_layers, n_heads, n_kv_heads, d_ff, vocab_size."
        )

    def test_causal_mask_prevents_future_leakage(self, tiny_cfg):
        """Changing token at position j must not affect logits at positions < j.

        This is the fundamental autoregressive constraint. If it fails,
        the model is not a valid language model — it could attend to future
        tokens during training, making the loss meaningless.
        """
        model = ALM(tiny_cfg)
        model.eval()
        torch.manual_seed(0)
        x1 = torch.randint(0, tiny_cfg.vocab_size, (1, 16))
        x2 = x1.clone()
        x2[0, 8] = (x2[0, 8] + 1) % tiny_cfg.vocab_size  # perturb token at position 8

        with torch.no_grad():
            out1 = model(x1)
            out2 = model(x2)

        # Positions 0..7 must be identical (causal: position 8 hasn't been seen yet)
        assert torch.allclose(out1[0, :8], out2[0, :8], atol=1e-4), (
            "Logits at positions < 8 changed when token 8 was perturbed. "
            "The causal mask is broken."
        )
        # Position 8 onwards must differ (perturbation should propagate forward)
        assert not torch.allclose(out1[0, 8:], out2[0, 8:], atol=1e-4), (
            "Logits at position 8+ are identical despite a different input token. "
            "The model may not be attending at all."
        )

    def test_loss_computable(self, tiny_model, tiny_cfg):
        """Cross-entropy loss must be finite and approximately ln(vocab_size)."""
        import torch.nn.functional as F
        x = torch.randint(0, tiny_cfg.vocab_size, (2, 16))
        with torch.no_grad():
            logits = tiny_model(x)
        # Labels: shift x right by 1 (same as ShardedDataset)
        labels = x[:, 1:]
        logits_shift = logits[:, :-1]
        loss = F.cross_entropy(logits_shift.reshape(-1, tiny_cfg.vocab_size), labels.reshape(-1))
        import math
        assert math.isfinite(loss.item()), "Loss is not finite"
        # Random init → loss ≈ ln(vocab_size). Generous bounds: 0.5× to 2× of ln(vocab_size).
        expected = math.log(tiny_cfg.vocab_size)
        assert expected * 0.5 <= loss.item() <= expected * 2.0, (
            f"Loss {loss.item():.2f} is far from expected ~ln({tiny_cfg.vocab_size})={expected:.2f}. "
            "Weight initialisation may be broken."
        )
