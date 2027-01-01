"""
ALM — decoder-only transformer, ~50M parameters.

Architecture (all hyperparameters come from ModelConfig):
  Token embedding (tied with output head)
  → N × TransformerBlock:
      pre-RMSNorm → GQA with RoPE → residual add
      pre-RMSNorm → SwiGLU FFN   → residual add
  → final RMSNorm
  → output head  (F.linear with shared embedding weight)

Design constraints:
  - No bias in any linear layer (LLaMA convention)
  - No position embedding tensor (RoPE is computed, not stored as params)
  - No dropout (decoder-only LM pretraining doesn't use it)
  - Forward pass only — training logic lives in alm.train / scripts/train.py
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from alm.config import ModelConfig


# ── RMSNorm ──────────────────────────────────────────────────────────────────


class RMSNorm(nn.Module):
    """Root-mean-square layer normalisation (Zhang & Sennrich, 2019).

    Normalises by RMS rather than (mean, std), dropping the mean-centering
    and bias term from LayerNorm.
    """

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.g = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., d_model)
        rms = x.pow(2).mean(-1, keepdim=True).add(self.eps).sqrt()
        return (x / rms) * self.g


# ── Rotary Position Embedding (RoPE) ─────────────────────────────────────────


def precompute_rope_freqs(head_dim: int, max_seq_len: int, theta: float) -> torch.Tensor:
    """Precompute complex rotation factors for RoPE (Su et al., 2021).

    Returns a complex64 tensor of shape (max_seq_len, head_dim // 2).
    Each entry e^{i·m·θⱼ} represents the rotation for position m and
    frequency pair j. Multiplying a complex-valued head slice by this
    tensor applies the rotation in O(head_dim) time with no explicit
    rotation matrix.

    Args:
        head_dim: Dimension of each attention head (must be even).
        max_seq_len: Maximum sequence length the model will be trained on.
        theta: RoPE base frequency (10 000 for LLaMA-1/2, 500 000 for LLaMA-3).
    """
    # θⱼ = 1 / theta^(2j/head_dim), j = 0..head_dim/2-1
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    # outer product: (max_seq_len, head_dim/2)
    freqs = torch.outer(t, inv_freq)
    # complex rotation: e^{i·freqs} = cos(freqs) + i·sin(freqs)
    return torch.polar(torch.ones_like(freqs), freqs)  # complex64


def apply_rope(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embeddings to x.

    Args:
        x: (B, T, n_heads, head_dim) float tensor.
        freqs: (max_seq_len, head_dim // 2) complex64 tensor from precompute_rope_freqs.

    Returns:
        x with RoPE applied, same shape and dtype as input.
    """
    # Reshape to complex: (B, T, n_heads, head_dim/2, 2) → (B, T, n_heads, head_dim/2) complex
    x_complex = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    # Trim freqs to actual sequence length, broadcast over B and n_heads
    freqs_t = freqs[: x.shape[1]].unsqueeze(0).unsqueeze(2)  # (1, T, 1, head_dim/2)
    # Rotate and convert back to real
    x_rotated = torch.view_as_real(x_complex * freqs_t)  # (B, T, n_heads, head_dim/2, 2)
    return x_rotated.flatten(3).type_as(x)


# ── GQA Attention ─────────────────────────────────────────────────────────────


class GQAAttention(nn.Module):
    """Grouped-Query Attention (Ainslie et al., 2023).

    n_heads query heads share n_kv_heads key/value heads.
    Each KV head serves n_heads // n_kv_heads query heads.
    With n_heads=8, n_kv_heads=2: each KV head serves 4 query heads,
    reducing KV-cache size by 4× vs MHA.

    Uses PyTorch's scaled_dot_product_attention with is_causal=True, which
    dispatches to FlashAttention on supported hardware and handles the causal
    mask automatically.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.groups = cfg.n_heads // cfg.n_kv_heads  # query heads per KV head

        kv_dim = cfg.n_kv_heads * self.head_dim

        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, kv_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, kv_dim, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape

        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim)

        # Apply rotary position embeddings to Q and K
        q = apply_rope(q, freqs)
        k = apply_rope(k, freqs)

        # Repeat K and V so each query head has a corresponding KV head
        # (B, T, n_kv_heads, head_dim) → (B, T, n_heads, head_dim)
        k = k.repeat_interleave(self.groups, dim=2)
        v = v.repeat_interleave(self.groups, dim=2)

        # scaled_dot_product_attention expects (B, n_heads, T, head_dim)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # is_causal=True: SDPA applies a causal mask internally, preventing
        # each position from attending to future positions. This is the
        # autoregressive constraint for language modelling. On CUDA with
        # PyTorch ≥2.0, this dispatches to the FlashAttention kernel.
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        # (B, n_heads, T, head_dim) → (B, T, d_model)
        out = out.transpose(1, 2).contiguous().view(B, T, -1)
        return self.o_proj(out)


# ── SwiGLU Feed-Forward Network ───────────────────────────────────────────────


class SwiGLU(nn.Module):
    """Gated feed-forward with Swish activation (Shazeer, 2020; LLaMA).

    SwiGLU(x) = (Swish(xW_gate) ⊙ xW_up) W_down

    Three projections instead of two vs. standard FFN. d_ff is set to
    ≈8/3 × d_model (rounded to nearest 64) to keep total FLOPs equal to
    a 4× standard FFN.
    """

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.gate = nn.Linear(d_model, d_ff, bias=False)
        self.up   = nn.Linear(d_model, d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # F.silu(x) = x * sigmoid(x) = Swish(x)
        return self.down(F.silu(self.gate(x)) * self.up(x))


# ── Transformer Block ─────────────────────────────────────────────────────────


class TransformerBlock(nn.Module):
    """Pre-norm transformer block: RMSNorm before each sub-layer.

    Pre-norm (applied before attention/FFN, not after) is the standard in
    modern LLMs. It ensures gradient flow through the residual stream is
    never blocked by a normalisation layer.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn  = GQAAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn   = SwiGLU(cfg.d_model, cfg.d_ff)

    def forward(self, x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), freqs)
        x = x + self.ffn(self.norm2(x))
        return x


# ── Full Model ────────────────────────────────────────────────────────────────


class ALM(nn.Module):
    """Ayman's Language Model — decoder-only transformer, ~50M parameters.

    Input:  (B, T) int64 token IDs
    Output: (B, T, vocab_size) float logits

    The output projection shares weights with the token embedding (tied
    embeddings). This saves 16.4M parameters (32k × 512) and empirically
    improves perplexity (Press & Wolf, 2017). Implementation: instead of a
    separate nn.Linear output head, we use F.linear(h, self.embedding.weight),
    which reads the same weight tensor without an extra copy.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(cfg) for _ in range(cfg.n_layers)]
        )
        self.norm = RMSNorm(cfg.d_model)

        # Precompute RoPE frequencies once; register as buffer so they move
        # to the correct device with .to(device) but are not treated as params.
        freqs = precompute_rope_freqs(
            head_dim=cfg.d_model // cfg.n_heads,
            max_seq_len=cfg.max_seq_len,
            theta=cfg.rope_theta,
        )
        self.register_buffer("rope_freqs", freqs, persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialise weights following the GPT-2 / LLaMA convention.

        - Embeddings: N(0, 0.02)
        - Linear weights: N(0, 0.02)
        - Output projections of residual branches are scaled by 1/√(2·n_layers)
          to keep the residual stream variance stable regardless of depth
          (this is the "scaled init" from the GPT-2 paper).
        """
        std = 0.02
        for name, p in self.named_parameters():
            if "embedding" in name:
                nn.init.normal_(p, mean=0.0, std=std)
            elif p.dim() >= 2:
                # Scale output projections (o_proj, down) by 1/√(2L)
                if "o_proj" in name or "down" in name:
                    nn.init.normal_(p, mean=0.0, std=std / math.sqrt(2 * self.cfg.n_layers))
                else:
                    nn.init.normal_(p, mean=0.0, std=std)
            elif p.dim() == 1:
                # RMSNorm gain — initialised to 1 already by RMSNorm.__init__
                pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T) int64 token IDs. T must be ≤ max_seq_len.

        Returns:
            logits: (B, T, vocab_size) float32
        """
        h = self.embedding(x)  # (B, T, d_model)
        for block in self.blocks:
            h = block(h, self.rope_freqs)
        h = self.norm(h)
        # Tied output projection: logits = h @ embedding.weight.T
        return F.linear(h, self.embedding.weight)

    def count_params(self) -> int:
        """Total trainable parameter count (embedding counted once, not twice)."""
        return sum(p.numel() for p in self.parameters())
