"""
Evaluation core — cross-entropy / perplexity over a data split.

Shared so that the exact same measurement is used
both by the standalone eval CLI and by the inline eval inside the training loop.
One implementation → the number the loop prints during training is directly
comparable to the number the eval script reports afterward.
"""

from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from alm.data import ShardedDataset


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    shard_paths: list[str],
    seq_len: int,
    batch_size: int,
    max_batches: int,
    device: torch.device,
) -> dict:
    """Compute mean token-level cross-entropy and perplexity over a split.

    Args:
        model: model in any mode; this fn sets eval() and restores train() if
            the model was training on entry.
        shard_paths: .bin shards to iterate.
        seq_len: context length (must match the model's max_seq_len).
        batch_size: forward-pass batch size.
        max_batches: stop after this many batches; 0 = full split.
        device: torch device.

    Returns dict: n_batches, n_tokens, mean_loss_nats, perplexity, elapsed_s.

    reduction="sum" accumulates absolute loss so batches of differing token
    counts are averaged correctly by total tokens at the end.
    """
    was_training = model.training
    model.eval()

    dataset = ShardedDataset(shard_paths, seq_len=seq_len)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=0)

    total_loss = 0.0
    total_tokens = 0
    n_batches = 0
    t0 = time.monotonic()

    for x, y in loader:
        if max_batches > 0 and n_batches >= max_batches:
            break
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)), y.view(-1), reduction="sum"
        )
        total_loss += loss.item()
        total_tokens += y.numel()
        n_batches += 1

    elapsed = time.monotonic() - t0
    mean_loss = total_loss / max(1, total_tokens)
    perplexity = math.exp(mean_loss) if total_tokens else float("inf")

    if was_training:
        model.train()

    return {
        "n_batches": n_batches,
        "n_tokens": total_tokens,
        "mean_loss_nats": round(mean_loss, 6),
        "perplexity": round(perplexity, 2),
        "elapsed_s": round(elapsed, 1),
    }
