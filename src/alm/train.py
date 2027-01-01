"""
Training utilities for ALM — optimizer, LR schedule, and checkpointing.

This module holds the *reusable, testable* pieces of the training loop. The
driver that wires them together lives in scripts/train.py; keeping the logic
here means the optimizer grouping, the schedule shape, and the checkpoint
round-trip can all be unit-tested without spinning up a full run.

Three responsibilities:
  1. build_optimizer  — AdamW with decoupled weight decay applied only to
     2-D weight matrices (not biases / norms / embeddings).
  2. build_scheduler  — linear warmup then cosine decay to a floor LR.
  3. save_checkpoint / load_checkpoint — persist and restore *everything*
     needed to resume a run bit-for-bit: model, optimizer, scheduler, step,
     and all RNG states, plus a provenance snapshot (config, git hash, DVC
     data hash) so a checkpoint is self-describing.
"""

from __future__ import annotations

import logging
import math
import os
import random
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

logger = logging.getLogger(__name__)


# ── Optimizer ─────────────────────────────────────────────────────────────────


def build_optimizer(
    model: torch.nn.Module,
    lr: float,
    weight_decay: float,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
) -> AdamW:
    """AdamW with weight decay applied only to 2-D weight matrices.

    Decoupled weight decay (AdamW) shrinks weights toward zero independently of
    the adaptive gradient step. But it should NOT touch parameters where
    shrinkage is meaningless or harmful:
      - biases (1-D) — there are none in this model, but guard anyway
      - RMSNorm gains (1-D) — decaying these pulls the norm scale toward 0
      - the embedding / tied output matrix is a *weight* matrix and IS decayed,
        matching GPT-2/LLaMA practice.

    The rule "decay iff tensor.dim() >= 2" cleanly separates weight matrices
    from norms/biases. betas=(0.9, 0.95) is the LLaMA/GPT-3 default (β2=0.95
    rather than Adam's 0.999 reacts faster to the changing gradient scale of a
    from-scratch run).

    Returns an AdamW optimizer with two param groups (decay, no_decay).
    """
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() >= 2:
            decay.append(p)
        else:
            no_decay.append(p)

    param_groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    logger.info(
        "Optimizer param groups: %d decayed tensors, %d non-decayed (norms/biases)",
        len(decay), len(no_decay),
    )
    return AdamW(param_groups, lr=lr, betas=betas, eps=eps)


# ── Learning-rate schedule ──────────────────────────────────────────────────────


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    max_steps: int,
    min_lr_ratio: float,
) -> LambdaLR:
    """Linear warmup → cosine decay to a floor of min_lr_ratio × peak.

    The returned LambdaLR multiplies the optimizer's base LR by a factor in
    [0, 1] each step:
      - steps 0..warmup_steps:  factor rises linearly 0 → 1
      - after warmup:           factor follows a half-cosine from 1 down to
                                min_lr_ratio, reaching the floor at max_steps
      - beyond max_steps:       clamped at min_lr_ratio (never negative)

    Warmup avoids the large, destabilising updates that a fresh (random) model
    would take at full LR; cosine decay is the empirically dominant shape for
    LM pretraining (smoother than step decay, better final loss than linear).
    """

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            # Linear warmup. +1 so step 0 isn't a dead (zero-LR) update.
            return (step + 1) / max(1, warmup_steps)
        # Progress through the decay phase, clamped to [0, 1].
        progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
        progress = min(1.0, progress)
        # Half-cosine: 1.0 at progress=0, 0.0 at progress=1.
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        # Rescale so the floor is min_lr_ratio, not 0.
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda)


# ── Reproducibility ─────────────────────────────────────────────────────────────


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and torch (CPU + CUDA) RNGs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _rng_state() -> dict:
    """Snapshot every RNG state needed to resume a run deterministically."""
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict) -> None:
    """Restore RNG states saved by _rng_state()."""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    # torch RNG state must be a ByteTensor on CPU.
    torch.set_rng_state(state["torch"].cpu() if torch.is_tensor(state["torch"]) else state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


# ── Provenance helpers ──────────────────────────────────────────────────────────


def git_commit_hash() -> str:
    """Return the current git commit hash, or 'unknown' if unavailable."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
            cwd=Path(__file__).resolve().parent,
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def dvc_data_hash(dvc_file: str = "data/processed.dvc") -> str:
    """Return the DVC md5 hash of the tracked data dir, or 'unknown'.

    Reads the .dvc pointer file directly (a tiny YAML) rather than shelling out
    to dvc, so it works even where the dvc CLI isn't installed. This pins the
    exact dataset version a checkpoint was trained on.
    """
    path = Path(dvc_file)
    if not path.exists():
        return "unknown"
    try:
        for line in path.read_text().splitlines():
            line = line.strip()
            if line.startswith("- md5:") or line.startswith("md5:"):
                return line.split("md5:", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


# ── Checkpointing ────────────────────────────────────────────────────────────────


def save_checkpoint(
    path: str | os.PathLike,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    step: int,
    config: dict,
    best_val_ppl: float | None = None,
) -> None:
    """Write a complete, resumable checkpoint.

    A checkpoint must contain everything needed to
    resume a run *identically*, not just the weights:
        model / optimizer / scheduler state, the global step, all RNG states,
        a full config snapshot, the git commit hash, and the DVC data hash.

    We write to a temp file and atomically rename, so a process killed mid-write
    can never leave a half-written (corrupt) checkpoint on disk — critical since
    the whole point is surviving ungraceful kills on ephemeral Modal containers.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "step": step,
        "rng": _rng_state(),
        "config": config,
        "git_commit": git_commit_hash(),
        "dvc_data_hash": dvc_data_hash(),
        "best_val_ppl": best_val_ppl,
    }

    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)  # atomic on the same filesystem
    logger.info("Checkpoint saved: %s (step %d)", path, step)


def load_checkpoint(
    path: str | os.PathLike,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler._LRScheduler | None = None,
    map_location: str | torch.device = "cpu",
    restore_rng: bool = True,
) -> dict:
    """Load a checkpoint and restore state in place.

    Restores the model always; restores optimizer/scheduler/RNG when those are
    provided (i.e. when resuming training, not when merely loading weights for
    eval). Returns the raw payload so the caller can read step / config / hashes.

    weights_only=False is required because the payload contains non-tensor
    Python objects (RNG tuples, config dict). This checkpoint is our own trusted
    artifact, so that is safe here.
    """
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and "scheduler" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler"])
    if restore_rng and "rng" in ckpt:
        _restore_rng_state(ckpt["rng"])
    logger.info(
        "Checkpoint loaded: %s (step %d, git %s)",
        path, ckpt.get("step", -1), str(ckpt.get("git_commit", "?"))[:8],
    )
    return ckpt
