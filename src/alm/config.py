"""
Configuration for the alm (Ayman's Language Model) project.

All hyperparameters are managed here via pydantic-settings so they can be
overridden from environment variables or .env files without touching code.

Parameter choices are justified below with full arithmetic. The target is a
decoder-only transformer at ~50M parameters trained on ~1B tokens.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class ModelConfig(BaseSettings):
    """
    Architecture hyperparameters. Every value is derived from the 50M-param
    budget and the chosen architecture stack:
    RoPE + GQA attention, RMSNorm (pre-norm), SwiGLU FFN, tied embeddings.

    Param-count breakdown (no-bias throughout):
    ─────────────────────────────────────────────────────────────────────
    Token embedding (tied with output head):
        vocab_size × d_model = 32 000 × 512               = 16 384 000

    Per transformer layer:
        Attention (GQA):
            Q  : d_model × d_model                        =    262 144
            K  : d_model × (n_kv_heads × head_dim)
                           = 512 × (2 × 64)               =     65 536
            V  : same as K                                =     65 536
            O  : d_model × d_model                        =    262 144
            subtotal                                       =    655 360

        SwiGLU FFN  (gate + up + down, no bias):
            gate: d_model × d_ff = 512 × 1408             =    720 896
            up  : d_model × d_ff                          =    720 896
            down: d_ff × d_model                          =    720 896
            subtotal                                       =  2 162 688

        RMSNorm (2 × d_model per layer)                   =      1 024 (negligible)

        Per-layer total                                    ≈  2 818 048

    n_layers = 12:  12 × 2 818 048                        = 33 816 576
    Grand total    = 33 816 576 + 16 384 000              ≈ 50 200 576  ✓
    ─────────────────────────────────────────────────────────────────────
    """

    model_config = SettingsConfigDict(env_prefix="ALM_MODEL_", env_file=".env")

    # ── Vocabulary ────────────────────────────────────────────────────────
    vocab_size: int = 32_000
    # Upper end of the 16–32k BPE range. The embedding table already costs
    # 32k × 512 = 16.4M params (33% of budget). Going to 64k would double
    # that to ~32.8M—unacceptable. 16k saves 8.2M params but hurts
    # coverage on rare words. LLaMA-1 used 32k as the reference point.

    # ── Depth / width ────────────────────────────────────────────────────
    n_layers: int = 12
    # Derived from the 50M target. See class docstring for full arithmetic.

    d_model: int = 512
    # Hidden dimension. Sets width of all projections. 512 matches
    # Pythia-70M and is a common width for this parameter scale.

    # ── Attention ────────────────────────────────────────────────────────
    n_heads: int = 8
    # head_dim = d_model / n_heads = 512 / 8 = 64.
    # head_dim=64 is the most common default (BERT, GPT-2, LLaMA-small).
    # Smaller heads lose per-head capacity; larger waste compute on
    # rarely-activated dimensions.

    n_kv_heads: int = 2
    # GQA with a 4:1 ratio (8 Q-heads, 2 KV-heads). Each KV head serves
    # 4 query heads. Reduces KV-cache by 4× vs MHA with minimal quality
    # loss. Ainslie et al. (GQA paper) show <1% perplexity gap at this
    # ratio for models ≤7B. 1 KV-head (MQA) is too aggressive at 50M
    # and noticeably degrades quality.

    # ── Feed-forward ─────────────────────────────────────────────────────
    d_ff: int = 1_408
    # SwiGLU FFN has gate + up + down projections. LLaMA convention:
    # d_ff ≈ 8/3 × d_model, rounded up to the nearest multiple of 64.
    # 8/3 × 512 = 1365.3 → 1408.
    # This gives an effective expansion of ~2.75×, slightly narrower than
    # the 4× used in vanilla transformers, compensating for the extra
    # SwiGLU gate projection.

    # ── Positional encoding ───────────────────────────────────────────────
    max_seq_len: int = 2_048
    # RoPE degrades beyond training length. 2048 is long enough to learn
    # coherent paragraphs; doubling to 4k quadruples attention compute
    # with no quality benefit at this parameter scale.

    rope_theta: float = 10_000.0
    # Original Su et al. value, also used in LLaMA-1/2. Controls the
    # frequency bands of the rotary embedding. Higher values (e.g. 500k
    # in LLaMA-3) extend useful context length; 10k is appropriate for
    # max_seq_len=2048.


class TrainConfig(BaseSettings):
    """Training hyperparameters. Defaults are scaffolding for local debug runs;
    Modal training runs will override batch_size via gradient accumulation."""

    model_config = SettingsConfigDict(env_prefix="ALM_TRAIN_", env_file=".env")

    batch_size: int = 32
    # Local debug default. On Modal, effective batch will be ≥512K
    # tokens/step via gradient accumulation. Set per run.

    lr: float = 3e-4
    # Standard peak LR for small AdamW-trained transformers (GPT-2,
    # Pythia, LLaMA). Decayed via cosine schedule to 10% of peak (3e-5).

    weight_decay: float = 0.1
    # Applied only to non-bias, non-norm parameters. Standard for
    # transformer training; balances regularization without excessive
    # shrinkage on well-conditioned weight matrices.

    grad_clip: float = 1.0
    # Clips global L2 gradient norm. Universal default in transformer
    # training since "Attention Is All You Need". Guards against loss
    # spikes from bad batches.

    warmup_steps: int = 2_000
    # ~2% of max_steps. Linear warmup from 0 prevents large early
    # gradient steps when weights are random and the loss surface is
    # chaotic. Convention from LLaMA and GPT-2.

    max_steps: int = 100_000
    # Ceiling only. At batch_size=512, seq_len=2048: tokens/step = 1M;
    # total = 100B tokens (above Chinchilla-optimal ~1B for 50M params).
    # Actual runs stop earlier based on eval. Config scaffolding only.

    checkpoint_every: int = 500
    # Modal containers are ephemeral. Saving every 500 steps (~500M
    # tokens at full batch) bounds the maximum work lost on a cold
    # restart.

    # ── LR schedule shape ──────────────────────────────
    min_lr_ratio: float = 0.1
    # Cosine schedule decays the peak LR down to min_lr_ratio × lr, i.e.
    # 3e-4 → 3e-5. Chinchilla/LLaMA never decay fully to 0; a 10% floor
    # keeps the model learning slowly at the end instead of freezing.

    # ── Effective batch via gradient accumulation ───────
    grad_accum_steps: int = 1
    # Micro-batches accumulated before each optimizer step. Effective batch
    # = batch_size × grad_accum_steps × seq_len tokens. Local debug uses 1;
    # on Modal we raise this to reach ~512K–1M tokens/step without needing
    # the GPU memory a single huge batch would require.

    seq_len: int = 2_048
    # Sequence length for training windows. Must equal ModelConfig.max_seq_len
    # (RoPE freqs are precomputed to that length). Kept here so the data
    # pipeline and loop read one value; a mismatch is asserted at startup.

    # ── Logging / checkpointing / reproducibility ───────
    log_every: int = 10
    # Steps between JSONL/CSV metric log lines (loss, lr, grad_norm, tok/s).

    eval_every: int = 1_000
    # Steps between held-out val perplexity evaluations during training.

    checkpoint_dir: str = "checkpoints"
    # Where checkpoint .pt files are written (step_<n>.pt + latest.pt).

    log_dir: str = "results/train_logs"
    # Where per-run metric logs (metrics.csv/.jsonl) and the loss plot go.

    seed: int = 1337
    # Global RNG seed (Python, NumPy, torch, CUDA). Saved in every checkpoint
    # and restored on resume so a killed-and-resumed run is bit-reproducible.

    amp: bool = False
    # Automatic mixed precision (bf16). Off by default for CPU debug runs;
    # set ALM_TRAIN_AMP=true on Modal GPU to halve memory and speed up matmuls.

    overfit_steps: int = 0
    # Debug mode: if >0, train on a single fixed batch for this many steps to
    # prove the loop can drive loss → ~0 (sanity check before any real run).
    # 0 = normal training.


class TokenizerConfig(BaseSettings):
    """Hyperparameters for training and loading the byte-level BPE tokenizer."""

    model_config = SettingsConfigDict(env_prefix="ALM_TOKENIZER_", env_file=".env")

    vocab_size: int = 32_000
    # Must equal ModelConfig.vocab_size. The embedding table is sized to
    # this value; a mismatch would silently corrupt the first forward pass.

    tokenizer_path: str = "data/tokenizer/tokenizer.json"
    # Saved by train_tokenizer.py; loaded by the model at train/eval time.

    min_frequency: int = 2
    # BPE merge rule: only merge a byte-pair if it appears ≥ 2× in the
    # training corpus. Setting to 1 produces noisier merge rules from
    # hapax legomena; >2 is over-aggressive at this corpus size.

    bos_token: str = "<|bos|>"
    eos_token: str = "<|eos|>"
    pad_token: str = "<|pad|>"
    # Special tokens. BOS is prepended to each document; EOS is appended
    # and acts as the document separator in the concatenated token stream.
    # PAD is reserved for future batched inference (never used in training).


class DataConfig(BaseSettings):
    """Parameters controlling corpus download and data preparation."""

    model_config = SettingsConfigDict(env_prefix="ALM_DATA_", env_file=".env")

    dataset: str = "tinystories"
    # Corpus identifier. Only TinyStories is supported by the data scripts.

    raw_dir: str = "data/raw"
    # Destination for downloaded .txt files from the corpus.

    processed_dir: str = "data/processed"
    # Destination for tokenized uint16 .bin shards.

    tokenizer_train_fraction: float = 1.0
    # Fraction of raw files used to train the BPE tokenizer.
    # For TinyStories this must be 1.0: the corpus uses a deliberately
    # limited children's vocabulary, so 5% of files (~1 file, 25M chars)
    # only yields ~25k unique BPE units — not enough to saturate a 32k
    # vocabulary. All 22 files (2.1M stories) are needed to reach exactly
    # 32 000. For large general-purpose corpora (e.g. FineWeb-Edu),
    # set ALM_DATA_TOKENIZER_TRAIN_FRACTION=0.01 to save time.

    shard_size: int = 10_000_000
    # Tokens per .bin shard at uint16 → 20 MB per shard. Small enough
    # that a single shard fits in L2/L3 cache on most machines; large
    # enough that shard-boundary overhead in the DataLoader is negligible.

    val_fraction: float = 0.005
    # 0.5% of documents held out for validation. On TinyStories (2.1M
    # stories) this is ~10k stories ≈ 2.4M tokens — enough for a stable
    # perplexity estimate without wasting training data.


class EvalConfig(BaseSettings):
    """Parameters for the evaluation harness (scripts/eval.py)."""

    model_config = SettingsConfigDict(env_prefix="ALM_EVAL_", env_file=".env")

    batch_size: int = 4
    # CPU default. Set ALM_EVAL_BATCH_SIZE=16 (or higher) when running on GPU.

    max_batches: int = 0
    # 0 = run on the full val set. Set to e.g. 32 for a fast smoke test
    # (~262k tokens, ~2 min on CPU). Perplexity is stable within ±0.5%
    # after ~50k tokens, so max_batches=25 (with batch_size=4, seq=2048)
    # is sufficient for a reliable estimate.

    results_dir: str = "results"
    # Directory where eval JSON outputs are written.
