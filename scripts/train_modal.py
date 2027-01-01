"""
scripts/train_modal.py — run ALM training on Modal.

This wraps the *unchanged* local training loop (scripts/train.py) in a Modal
function so it runs on a cloud GPU, reading data from and checkpointing to a
persistent Modal Volume. Nothing about the training logic changes between local
and cloud — the loop, checkpointing, resume, and inline eval are identical; only
the environment (GPU, data location, checkpoint location) differs, and that is
injected via environment variables (TrainConfig / DataConfig read them).

Design
──────
- A single persistent Volume ("alm-vol") holds both the input data and the
  output checkpoints, so a preempted run resumes from the same Volume.
    /vol/data/processed/   ← uploaded .bin shards (train_*.bin, val_*.bin)
    /vol/data/tokenizer/   ← tokenizer.json
    /vol/checkpoints/      ← step_*.pt, latest.pt, best.pt (written by the loop)
    /vol/logs/             ← metrics.csv / .jsonl
- The training loop runs IN-PROCESS inside the Modal function (via runpy) so
  Modal's shutdown SIGINT reaches our graceful-checkpoint signal handler.
- The Volume is committed in a finally block so checkpoints survive the run.

Usage
─────
    # One-time: push local prepared data to the Volume (~0.9 GB for TinyStories).
    modal run scripts/train_modal.py::upload_data

    # Reproduce the released 50M run (~1B tokens, ~7 h on L4):
    modal run --detach scripts/train_modal.py::train --gpu L4 --max-steps 3800 \
        --batch-size 8 --grad-accum 16 --checkpoint-every 400

    # Resume the last checkpoint after a preemption:
    modal run scripts/train_modal.py::train --resume /vol/checkpoints/latest.pt

    # Official full-split perplexity of best.pt:
    modal run scripts/train_modal.py::evaluate_checkpoint

GPU note: T4 has no bf16 tensor cores and measured ~4.7k tok/s on this model,
against ~40k tok/s on L4. Use --gpu L4 for real runs. The CLI defaults are only
a starting point; pass the batch settings above to stay within GPU memory.
"""

import sys
from pathlib import Path

import modal

# ── Paths ───────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent
VOL_MOUNT = "/vol"

# ── Image ───────────────────────────────────────────────────────────────────
# Start from a slim Debian + Python, install exactly the training deps (no
# matplotlib/modal needed inside the container), then copy our source in.
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.4.1",
        "numpy>=1.26",
        "tokenizers>=0.19,<1",
        "pydantic-settings>=2.2",
    )
    # Copy the package and scripts into the container image. Placed last so code
    # edits don't invalidate the (expensive) pip layer above.
    .add_local_dir(str(PROJECT_ROOT / "src"), remote_path="/root/src")
    .add_local_dir(str(PROJECT_ROOT / "scripts"), remote_path="/root/scripts")
)

app = modal.App("alm-train", image=image)

# Persistent Volume holding data + checkpoints across runs/preemptions.
vol = modal.Volume.from_name("alm-vol", create_if_missing=True)


# ── Data upload (local → Volume) ─────────────────────────────────────────────


@app.local_entrypoint()
def upload_data():
    """Push locally-prepared data (shards + tokenizer) to the Volume.

    Run once after prepare_data.py. Idempotent — re-running overwrites.
    """
    processed = PROJECT_ROOT / "data" / "processed"
    tokenizer = PROJECT_ROOT / "data" / "tokenizer"
    if not processed.exists():
        raise SystemExit(f"No processed data at {processed}. Run prepare_data.py first.")

    print(f"Uploading {processed} and {tokenizer} to Volume 'alm-vol'…")
    with vol.batch_upload(force=True) as batch:
        batch.put_directory(str(processed), "/data/processed")
        if tokenizer.exists():
            batch.put_directory(str(tokenizer), "/data/tokenizer")
    print("Upload complete. Data is now at /vol/data/ inside the container.")


# ── Training function (runs on GPU) ──────────────────────────────────────────


def _run_training(resume: str | None, extra_argv: list[str], env: dict) -> None:
    """Run the local training loop in-process so signals reach its handler."""
    import os
    import runpy

    os.environ.update(env)
    # Point the loop at Volume-backed data and checkpoint dirs.
    os.environ.setdefault("ALM_DATA_PROCESSED_DIR", f"{VOL_MOUNT}/data/processed")
    os.environ.setdefault("ALM_TRAIN_CHECKPOINT_DIR", f"{VOL_MOUNT}/checkpoints")
    os.environ.setdefault("ALM_TRAIN_LOG_DIR", f"{VOL_MOUNT}/logs")
    os.environ.setdefault("ALM_TRAIN_AMP", "true")  # bf16 on GPU

    sys.path.insert(0, "/root/src")
    argv = ["train.py", *extra_argv]
    if resume:
        argv += ["--resume", resume]
    sys.argv = argv
    print(f"Launching training with argv: {argv}")
    try:
        runpy.run_path("/root/scripts/train.py", run_name="__main__")
    finally:
        # Persist all checkpoints/logs written during the run to the Volume,
        # even if training raised or was interrupted.
        vol.commit()
        print("Volume committed (checkpoints + logs persisted).")


# GPU is bound at decoration time, so we expose one function per allowed GPU and
# select via the --gpu flag.
@app.function(gpu="T4", volumes={VOL_MOUNT: vol}, timeout=12 * 60 * 60)
def train_t4(resume: str | None, extra_argv: list[str], env: dict):
    _run_training(resume, extra_argv, env)


@app.function(gpu="L4", volumes={VOL_MOUNT: vol}, timeout=12 * 60 * 60)
def train_l4(resume: str | None, extra_argv: list[str], env: dict):
    _run_training(resume, extra_argv, env)


# ── Evaluation (official full-val perplexity on a Volume checkpoint) ─────────


@app.function(gpu="L4", volumes={VOL_MOUNT: vol}, timeout=30 * 60)
def eval_remote(checkpoint: str, split: str, batch_size: int, max_batches: int) -> dict:
    """Load a Volume checkpoint and compute perplexity on a full split (GPU)."""
    import sys as _sys

    _sys.path.insert(0, "/root/src")
    import torch

    from alm.config import ModelConfig
    from alm.data import get_shard_paths
    from alm.evaluation import evaluate
    from alm.model import ALM
    from alm.train import load_checkpoint

    device = torch.device("cuda")
    cfg = ModelConfig()
    model = ALM(cfg).to(device)
    load_checkpoint(checkpoint, model=model, map_location=device, restore_rng=False)
    shards = get_shard_paths(f"{VOL_MOUNT}/data/processed", split)
    res = evaluate(model, shards, seq_len=cfg.max_seq_len,
                   batch_size=batch_size, max_batches=max_batches, device=device)
    print(f"EVAL split={split} checkpoint={checkpoint} → {res}")
    return res


@app.local_entrypoint()
def evaluate_checkpoint(
    checkpoint: str = "/vol/checkpoints/best.pt",
    split: str = "val",
    batch_size: int = 16,
    max_batches: int = 0,  # 0 = full split (the official, committed comparison)
):
    """Run the official full-val perplexity eval on a Volume checkpoint."""
    res = eval_remote.remote(checkpoint, split, batch_size, max_batches)
    print(f"\n=== {split} perplexity for {checkpoint} ===")
    print(f"  tokens:     {res['n_tokens']:,}")
    print(f"  loss (nats):{res['mean_loss_nats']}")
    print(f"  perplexity: {res['perplexity']}")


@app.local_entrypoint()
def train(
    gpu: str = "T4",
    resume: str = "",
    max_steps: int = 1000,
    batch_size: int = 16,
    grad_accum: int = 32,
    warmup_steps: int = -1,
    eval_every: int = 200,
    eval_max_batches: int = 40,
    checkpoint_every: int = 200,
):
    """Launch a training run on Modal.

    Default effective batch:
      effective tokens/step = batch_size × grad_accum × seq_len
                            = 16 × 32 × 2048 ≈ 1.05M tokens/step
      max_steps=1000 → ~1.05B tokens.

    Args:
        gpu: "T4" (default) or "L4".
        resume: Volume path to a checkpoint (e.g. /vol/checkpoints/latest.pt).
        max_steps, batch_size, grad_accum, eval_every, checkpoint_every: passed
            through to the training loop as env/CLI overrides.
    """
    # Default warmup to ~8% of the run when not given (the config default of 2000
    # would never complete on a large-effective-batch run of a few thousand steps).
    if warmup_steps < 0:
        warmup_steps = max(1, round(0.08 * max_steps))

    env = {
        "ALM_TRAIN_MAX_STEPS": str(max_steps),
        "ALM_TRAIN_BATCH_SIZE": str(batch_size),
        "ALM_TRAIN_GRAD_ACCUM_STEPS": str(grad_accum),
        "ALM_TRAIN_WARMUP_STEPS": str(warmup_steps),
        "ALM_TRAIN_EVAL_EVERY": str(eval_every),
        "ALM_TRAIN_CHECKPOINT_EVERY": str(checkpoint_every),
        # Cap inline eval to a subset so it costs seconds, not minutes. The full
        # 4.4M-token val takes ~170s on T4; 40 batches (~330k tokens) is a stable
        # PPL estimate (SE < 1%) in a few seconds. Final eval uses the full set.
        "ALM_EVAL_MAX_BATCHES": str(eval_max_batches),
    }
    extra_argv: list[str] = []  # config comes via env; keep CLI minimal
    resume_arg = resume or None

    fn = {"T4": train_t4, "L4": train_l4}.get(gpu.upper())
    if fn is None:
        raise SystemExit(f"Unsupported --gpu {gpu!r}. Use T4 or L4.")

    print(f"Dispatching training on {gpu.upper()} (max_steps={max_steps}, "
          f"warmup={warmup_steps}, eff. batch ~ "
          f"{batch_size * grad_accum * 2048:,} tokens/step, "
          f"~{batch_size * grad_accum * 2048 * max_steps / 1e9:.2f}B tokens)…")
    fn.remote(resume_arg, extra_argv, env)
    print("Run finished. Checkpoints are on Volume 'alm-vol' at /vol/checkpoints.")
