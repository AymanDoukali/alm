"""
scripts/train.py — ALM training loop (runs locally on CPU or on a cloud GPU).

It is written to run correctly on a CPU with a
tiny model so the whole loop — grad accumulation, clipping, LR schedule,
logging, checkpointing, and resume — can be proven before any GPU credit is
spent.

Usage
─────
    # Overfit sanity check — drive loss → ~0 on ONE fixed batch (no data needed
    # beyond a single shard). Proves the loop can actually learn.
    python scripts/train.py --overfit-steps 200 \
        --tiny --batch-size 4 --seq-len 128

    # Short real run on the prepared TinyStories shards:
    python scripts/train.py --max-steps 100 --tiny --log-every 10

    # Resume from the last checkpoint:
    python scripts/train.py --resume checkpoints/latest.pt

Flags override TrainConfig; TrainConfig reads env/.env; env overrides code
defaults. `--tiny` swaps in a small ModelConfig so CPU runs are fast.

Checkpointing
─────────────
Writes checkpoints/step_<n>.pt every `checkpoint_every` steps AND
checkpoints/latest.pt (a copy) for easy resume. On Ctrl-C / SIGTERM it saves a
final checkpoint before exiting, so an ungraceful kill loses at most a few steps.
"""

import argparse
import csv
import json
import logging
import math
import signal
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

# Add src/ to path so we can import alm without an editable install.
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from alm.config import DataConfig, EvalConfig, ModelConfig, TrainConfig
from alm.data import ShardedDataset, get_shard_paths
from alm.evaluation import evaluate
from alm.model import ALM
from alm.train import (
    build_optimizer,
    build_scheduler,
    load_checkpoint,
    save_checkpoint,
    set_seed,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)


# ── Argument parsing ──────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train ALM.")
    p.add_argument("--resume", type=str, default=None,
                   help="Path to a checkpoint to resume from.")
    p.add_argument("--max-steps", type=int, default=0,
                   help="Override TrainConfig.max_steps (optimizer steps).")
    p.add_argument("--batch-size", type=int, default=0,
                   help="Override micro-batch size.")
    p.add_argument("--seq-len", type=int, default=0,
                   help="Override sequence length (must be ≤ model max_seq_len).")
    p.add_argument("--grad-accum", type=int, default=0,
                   help="Override gradient-accumulation steps.")
    p.add_argument("--log-every", type=int, default=0,
                   help="Override steps between metric log lines.")
    p.add_argument("--checkpoint-every", type=int, default=0,
                   help="Override steps between checkpoints.")
    p.add_argument("--overfit-steps", type=int, default=0,
                   help="Overfit a single fixed batch for N steps (sanity check).")
    p.add_argument("--tiny", action="store_true",
                   help="Use a tiny ModelConfig for fast CPU debugging.")
    return p.parse_args()


# ── Model config selection ──────────────────────────────────────────────────────


def build_model_config(tiny: bool, seq_len: int) -> ModelConfig:
    """Return the model config. --tiny gives a fast CPU-debuggable model."""
    if tiny:
        # ~1.6M params: big enough to exercise every code path, small enough
        # to overfit a batch in seconds on a laptop CPU.
        return ModelConfig(
            n_layers=2, d_model=128, n_heads=4, n_kv_heads=2,
            d_ff=256, vocab_size=32_000, max_seq_len=max(seq_len, 128),
        )
    return ModelConfig()


# ── Metric logging ──────────────────────────────────────────────────────────────


class MetricLogger:
    """Append-only CSV + JSONL metric log for one run.

    Two formats on purpose: CSV loads straight into pandas/matplotlib for the
    loss curve; JSONL is convenient for streaming/inspection. This
    is a lightweight experiment record with no hosted tracker.
    """

    FIELDS = ["step", "loss", "lr", "grad_norm", "tokens_per_s", "elapsed_s",
              "val_ppl", "val_loss"]

    def __init__(self, log_dir: str) -> None:
        self.dir = Path(log_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.dir / "metrics.csv"
        self.jsonl_path = self.dir / "metrics.jsonl"
        # Write CSV header only if the file is new (so resume appends cleanly).
        if not self.csv_path.exists():
            with self.csv_path.open("w", newline="") as f:
                csv.writer(f).writerow(self.FIELDS)

    def log(self, row: dict) -> None:
        with self.csv_path.open("a", newline="") as f:
            csv.writer(f).writerow([row.get(k, "") for k in self.FIELDS])
        with self.jsonl_path.open("a") as f:
            f.write(json.dumps(row) + "\n")


# ── Infinite batch iterator ──────────────────────────────────────────────────────


def infinite_batches(loader: DataLoader):
    """Yield batches forever, restarting the DataLoader at each epoch end.

    Training is measured in optimizer steps, not epochs, so we loop over the
    (finite) dataset repeatedly until max_steps is reached.
    """
    while True:
        for batch in loader:
            yield batch


# ── Training ──────────────────────────────────────────────────────────────────


def main() -> None:
    args = parse_args()

    train_cfg = TrainConfig()
    data_cfg = DataConfig()

    # Resolve overrides (CLI > env/.env-backed config).
    max_steps = args.max_steps or train_cfg.max_steps
    batch_size = args.batch_size or train_cfg.batch_size
    seq_len = args.seq_len or train_cfg.seq_len
    grad_accum = args.grad_accum or train_cfg.grad_accum_steps
    log_every = args.log_every or train_cfg.log_every
    checkpoint_every = args.checkpoint_every or train_cfg.checkpoint_every
    overfit_steps = args.overfit_steps or train_cfg.overfit_steps

    model_cfg = build_model_config(args.tiny, seq_len)
    assert seq_len <= model_cfg.max_seq_len, (
        f"seq_len={seq_len} exceeds model max_seq_len={model_cfg.max_seq_len}"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(train_cfg.seed)
    logger.info("Device: %s | seed: %d", device, train_cfg.seed)

    # ── Build model / optimizer / scheduler ─────────────────────────────────
    model = ALM(model_cfg).to(device)
    logger.info("Model: %s params", f"{model.count_params():,}")
    optimizer = build_optimizer(model, lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)
    scheduler = build_scheduler(
        optimizer,
        warmup_steps=train_cfg.warmup_steps if not overfit_steps else 0,
        max_steps=overfit_steps or max_steps,
        min_lr_ratio=train_cfg.min_lr_ratio,
    )

    # AMP (bf16). bf16 needs no gradient scaler (unlike fp16), so the loop is
    # identical with/without AMP apart from the autocast context.
    use_amp = train_cfg.amp and device.type == "cuda"
    amp_dtype = torch.bfloat16

    config_snapshot = {
        "model": model_cfg.model_dump(),
        "train": train_cfg.model_dump(),
        "data": data_cfg.model_dump(),
        "resolved": {
            "max_steps": max_steps, "batch_size": batch_size, "seq_len": seq_len,
            "grad_accum": grad_accum, "overfit_steps": overfit_steps,
        },
    }

    # ── Resume ──────────────────────────────────────────────────────────────
    start_step = 0
    best_val_ppl = float("inf")
    if args.resume:
        ckpt = load_checkpoint(
            args.resume, model=model, optimizer=optimizer, scheduler=scheduler,
            map_location=device, restore_rng=True,
        )
        start_step = ckpt["step"]
        if ckpt.get("best_val_ppl") is not None:
            best_val_ppl = ckpt["best_val_ppl"]
        logger.info("Resumed at step %d (best val ppl so far: %.2f)",
                    start_step, best_val_ppl)

    # ── Data ────────────────────────────────────────────────────────────────
    # num_workers=0 keeps the loop deterministic (single RNG stream) and avoids
    # Windows multiprocessing pickling headaches during local debugging.
    # On resume, skip the chunks already consumed so the data stream continues
    # from where the killed run left off instead of restarting at shard 0.
    # Each optimizer step consumes grad_accum × batch_size chunks.
    start_chunk = 0 if overfit_steps else start_step * grad_accum * batch_size
    shard_paths = get_shard_paths(data_cfg.processed_dir, "train")
    dataset = ShardedDataset(shard_paths, seq_len=seq_len, start_chunk=start_chunk)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=0)
    batches = infinite_batches(loader)
    if start_chunk:
        logger.info("Resuming data stream at chunk %d", start_chunk)

    # Val shards for inline periodic evaluation (skipped in overfit mode).
    eval_cfg = EvalConfig()
    val_shard_paths = None
    if not overfit_steps and train_cfg.eval_every > 0:
        try:
            val_shard_paths = get_shard_paths(data_cfg.processed_dir, "val")
        except (FileNotFoundError, ValueError):
            logger.warning("No val shards found — inline eval disabled.")

    # Overfit mode: grab ONE batch and reuse it every step.
    fixed_batch = next(batches) if overfit_steps else None
    if overfit_steps:
        logger.info("OVERFIT MODE: reusing one fixed batch for %d steps", overfit_steps)
        max_steps = overfit_steps

    metrics = MetricLogger(train_cfg.log_dir)
    ckpt_dir = Path(train_cfg.checkpoint_dir)

    # ── Graceful-shutdown checkpoint on SIGINT/SIGTERM ──────────────────────
    stop = {"now": False}

    def _handle_signal(signum, frame):
        logger.warning("Signal %s received — will checkpoint and exit.", signum)
        stop["now"] = True

    signal.signal(signal.SIGINT, _handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_signal)

    def _save(step: int, path_name: str = None) -> None:
        # Default: write step_<n>.pt AND latest.pt (mirror for one-flag resume).
        # path_name overrides to write a single named checkpoint (e.g. best.pt).
        targets = [f"step_{step}.pt", "latest.pt"] if path_name is None else [path_name]
        for name in targets:
            save_checkpoint(
                ckpt_dir / name,
                model=model, optimizer=optimizer, scheduler=scheduler,
                step=step, config=config_snapshot, best_val_ppl=best_val_ppl,
            )

    # ── Loop ────────────────────────────────────────────────────────────────
    model.train()
    step = start_step
    t0 = time.monotonic()
    tokens_since_log = 0
    t_log = t0

    try:
        while step < max_steps and not stop["now"]:
            optimizer.zero_grad(set_to_none=True)
            loss_accum = 0.0

            # Gradient accumulation: sum grads over `grad_accum` micro-batches,
            # scaling each loss by 1/grad_accum so the effective loss is the mean.
            for _ in range(grad_accum):
                x, y = fixed_batch if overfit_steps else next(batches)
                x, y = x.to(device), y.to(device)

                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    logits = model(x)
                    loss = F.cross_entropy(
                        logits.view(-1, logits.size(-1)), y.view(-1)
                    )
                (loss / grad_accum).backward()
                loss_accum += loss.item() / grad_accum
                tokens_since_log += x.numel()

            # Clip the GLOBAL grad norm across all params, then step.
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), train_cfg.grad_clip
            )
            optimizer.step()
            scheduler.step()
            step += 1

            if step % log_every == 0 or step == max_steps:
                now = time.monotonic()
                tok_per_s = tokens_since_log / max(1e-9, now - t_log)
                row = {
                    "step": step,
                    "loss": round(loss_accum, 6),
                    "lr": round(scheduler.get_last_lr()[0], 8),
                    "grad_norm": round(float(grad_norm), 4),
                    "tokens_per_s": round(tok_per_s, 1),
                    "elapsed_s": round(now - t0, 1),
                }
                metrics.log(row)
                logger.info(
                    "step %d/%d | loss %.4f | ppl %.1f | lr %.2e | gnorm %.2f | %.0f tok/s",
                    step, max_steps, row["loss"], math.exp(min(row["loss"], 20)),
                    row["lr"], row["grad_norm"], row["tokens_per_s"],
                )
                tokens_since_log = 0
                t_log = now

            # ── Inline periodic val eval + best-checkpoint tracking ─────────
            if (val_shard_paths and train_cfg.eval_every > 0
                    and step % train_cfg.eval_every == 0):
                res = evaluate(
                    model, val_shard_paths, seq_len=seq_len,
                    batch_size=eval_cfg.batch_size,
                    max_batches=eval_cfg.max_batches, device=device,
                )
                logger.info(
                    "[eval] step %d | val ppl %.2f | val loss %.4f | %d tok in %.1fs",
                    step, res["perplexity"], res["mean_loss_nats"],
                    res["n_tokens"], res["elapsed_s"],
                )
                metrics.log({"step": step, "loss": "", "lr": "", "grad_norm": "",
                             "tokens_per_s": "", "elapsed_s": "",
                             "val_ppl": res["perplexity"],
                             "val_loss": res["mean_loss_nats"]})
                # Save the best-so-far checkpoint (lowest val perplexity).
                if res["perplexity"] < best_val_ppl:
                    best_val_ppl = res["perplexity"]
                    _save(step, path_name="best.pt")
                    logger.info("[eval] new best val ppl %.2f → saved best.pt",
                                best_val_ppl)

            if checkpoint_every and step % checkpoint_every == 0:
                _save(step)

    finally:
        # Always checkpoint on exit (normal end, signal, or exception) so no
        # ungraceful kill loses more than the current partial step.
        if step > start_step:
            logger.info("Saving final checkpoint at step %d…", step)
            _save(step)

    logger.info("Training stopped at step %d (max_steps=%d).", step, max_steps)


if __name__ == "__main__":
    main()
