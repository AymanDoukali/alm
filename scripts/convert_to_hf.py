"""
scripts/convert_to_hf.py — export the custom ALM checkpoint to HF Llama format.

Why this exists
───────────────
Our `ALM` is a bespoke nn.Module. To reach the standard deploy toolchain
(llama.cpp → GGUF → 4-bit → phone CPU) we first re-express it as a
`transformers.LlamaForCausalLM`, because our architecture *is* Llama-shaped
(RoPE + GQA + RMSNorm + SwiGLU + tied embeddings). Once in HF format,
llama.cpp's `convert_hf_to_gguf.py` handles both weights and the tokenizer.

The one non-trivial step: RoPE convention
──────────────────────────────────────────
Our `apply_rope` pairs ADJACENT head dimensions (0,1),(2,3),… into complex
numbers — the "interleaved" convention used by Meta's original LLaMA. HF Llama
instead uses `rotate_half`, which pairs (i, i+d/2) — the "half-rotation" /
GPT-NeoX convention. The two are NOT interchangeable for the same q/k weights.
To make an HF model behave identically, we PERMUTE the rows of q_proj and k_proj
— exactly the permutation HF's own Meta→HF converter applies. If we get this
wrong, the exported model's logits are garbage; the parity check at the bottom
is the gate that proves we got it right.

Run:
    python scripts/convert_to_hf.py --checkpoint models/best.pt --out models/alm-hf
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from alm.config import ModelConfig, TokenizerConfig
from alm.model import ALM


def permute_for_hf(w: torch.Tensor, n_heads: int, head_dim: int) -> torch.Tensor:
    """Convert interleaved-RoPE q/k weights to HF's half-rotation layout.

    w has shape (n_heads*head_dim, hidden). We view it as (n_heads, head_dim/2,
    2, hidden), swap the (head_dim/2, 2) axes, and flatten back. This reorders
    each head's rows from [r0,i0,r1,i1,…] (interleaved real/imag pairs) to
    [r0,r1,…,i0,i1,…] (first-half / second-half), which is what rotate_half
    expects. It is its own inverse-shaped transform (transpose of a 2-axis view).
    """
    dim1, dim2 = w.shape
    return (
        w.view(n_heads, head_dim // 2, 2, dim2)
        .transpose(1, 2)
        .reshape(dim1, dim2)
    )


def build_hf_config(cfg: ModelConfig):
    from transformers import LlamaConfig

    return LlamaConfig(
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.d_model,
        intermediate_size=cfg.d_ff,
        num_hidden_layers=cfg.n_layers,
        num_attention_heads=cfg.n_heads,
        num_key_value_heads=cfg.n_kv_heads,
        max_position_embeddings=cfg.max_seq_len,
        rms_norm_eps=1e-6,          # matches RMSNorm(eps=1e-6)
        rope_theta=cfg.rope_theta,
        hidden_act="silu",          # SwiGLU uses SiLU (Swish)
        tie_word_embeddings=True,   # tied input/output embeddings
        attention_bias=False,
        mlp_bias=False,
    )


def convert_state_dict(sd: dict, cfg: ModelConfig) -> dict:
    """Map ALM param names → HF Llama param names, permuting q/k for RoPE."""
    head_dim = cfg.d_model // cfg.n_heads
    hf = {}
    hf["model.embed_tokens.weight"] = sd["embedding.weight"]
    for i in range(cfg.n_layers):
        p = f"blocks.{i}."
        h = f"model.layers.{i}."
        hf[h + "input_layernorm.weight"] = sd[p + "norm1.g"]
        hf[h + "self_attn.q_proj.weight"] = permute_for_hf(
            sd[p + "attn.q_proj.weight"], cfg.n_heads, head_dim)
        hf[h + "self_attn.k_proj.weight"] = permute_for_hf(
            sd[p + "attn.k_proj.weight"], cfg.n_kv_heads, head_dim)
        hf[h + "self_attn.v_proj.weight"] = sd[p + "attn.v_proj.weight"]
        hf[h + "self_attn.o_proj.weight"] = sd[p + "attn.o_proj.weight"]
        hf[h + "post_attention_layernorm.weight"] = sd[p + "norm2.g"]
        hf[h + "mlp.gate_proj.weight"] = sd[p + "ffn.gate.weight"]
        hf[h + "mlp.up_proj.weight"] = sd[p + "ffn.up.weight"]
        hf[h + "mlp.down_proj.weight"] = sd[p + "ffn.down.weight"]
    hf["model.norm.weight"] = sd["norm.g"]
    return hf


def save_tokenizer(out_dir: Path, tok_cfg: TokenizerConfig) -> None:
    """Wrap our byte-level BPE tokenizer.json as an HF fast tokenizer and save."""
    from transformers import PreTrainedTokenizerFast

    tok = PreTrainedTokenizerFast(
        tokenizer_file=tok_cfg.tokenizer_path,
        bos_token=tok_cfg.bos_token,
        eos_token=tok_cfg.eos_token,
        pad_token=tok_cfg.pad_token,
    )
    tok.save_pretrained(out_dir)


@torch.no_grad()
def parity_check(alm: ALM, hf_model, cfg: ModelConfig, seq_len: int = 64) -> float:
    """Return max abs logit difference between ALM and the HF model.

    A tiny value (≈1e-3 in fp32) proves the weight mapping AND the RoPE
    permutation are correct; a large value (logits ~uncorrelated) means the
    convention is wrong.
    """
    alm.eval()
    hf_model.eval()
    ids = torch.randint(0, cfg.vocab_size, (1, seq_len))
    alm_logits = alm(ids)
    hf_logits = hf_model(ids).logits
    return (alm_logits - hf_logits).abs().max().item()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="models/best.pt")
    ap.add_argument("--out", default="models/alm-hf")
    ap.add_argument("--tolerance", type=float, default=1e-2,
                    help="Max allowed logit diff for the parity gate.")
    args = ap.parse_args()

    from transformers import LlamaForCausalLM

    cfg = ModelConfig()
    tok_cfg = TokenizerConfig()

    # Load ALM and its trained weights.
    print(f"Loading ALM checkpoint {args.checkpoint} …")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    alm = ALM(cfg)
    alm.load_state_dict(ckpt["model"])

    # Build HF Llama and load the mapped weights.
    print("Building HF LlamaForCausalLM and mapping weights …")
    hf_cfg = build_hf_config(cfg)
    hf_model = LlamaForCausalLM(hf_cfg)
    hf_sd = convert_state_dict(ckpt["model"], cfg)
    # tie_word_embeddings=True means lm_head.weight aliases embed_tokens; loading
    # with strict=False lets us skip the (tied) lm_head key without error.
    missing, unexpected = hf_model.load_state_dict(hf_sd, strict=False)
    # The only acceptable "missing" key is the tied lm_head.
    assert not unexpected, f"Unexpected keys: {unexpected}"
    assert set(missing) <= {"lm_head.weight"}, f"Unexpected missing keys: {missing}"

    # ── Correctness gate ────────────────────────────────────────────────────
    max_diff = parity_check(alm, hf_model, cfg)
    print(f"\nParity check: max |delta logit| = {max_diff:.3e}  (tol {args.tolerance})")
    if max_diff > args.tolerance:
        raise SystemExit(
            f"PARITY FAILED ({max_diff:.3e} > {args.tolerance}). The RoPE "
            "permutation or weight mapping is wrong — do NOT ship this export."
        )
    print("PARITY OK — exported HF model matches ALM.\n")

    # Save model + tokenizer.
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    hf_model.save_pretrained(out, safe_serialization=True)
    save_tokenizer(out, tok_cfg)
    print(f"Saved HF model + tokenizer to {out}")


if __name__ == "__main__":
    main()
