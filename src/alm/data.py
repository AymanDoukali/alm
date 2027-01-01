"""
Data pipeline — streaming IterableDataset over pre-processed binary shards.

Design rationale
────────────────
Data is pre-tokenized and chunked offline (by scripts/prepare_data.py) into
uint16 binary shards on disk. At training time, ShardedDataset streams through
these shards without loading them into RAM.

Why binary shards instead of arrow/parquet?
- np.memmap opens a shard as a direct view of on-disk memory. The OS handles
  paging — only accessed pages are in RAM at any moment. No serialization
  overhead, no schema parsing.
- uint16 stores IDs 0–65535; our 32k vocab fits with room to spare, at half
  the memory cost of int32. We cast to int64 at yield time (required by
  PyTorch's CrossEntropyLoss).

Why shuffle at document level, not token level?
- Shuffling individual tokens would destroy linguistic coherence. Shuffling
  documents preserves the structure within each story while randomising the
  order in which the model sees documents across training. The shard is built
  from a pre-shuffled document list (scripts/prepare_data.py), so each epoch
  over the shards naturally presents documents in a random order.

Why (seq_len + 1) tokens per chunk?
- Language modelling needs inputs x and labels y = x shifted right by 1.
  Storing seq_len + 1 contiguous tokens per window means we can split at
  yield time with zero extra bookkeeping: x = chunk[:-1], y = chunk[1:].
  The alternative (separate input/label shards) doubles storage and adds
  synchronisation complexity.
"""

import glob
import logging
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import IterableDataset

logger = logging.getLogger(__name__)


class ShardedDataset(IterableDataset):
    """Streams (input, label) token pairs from uint16 .bin shards on disk.

    Args:
        shard_paths: List of paths to .bin shard files (uint16 token arrays).
        seq_len: Sequence length for each sample. Each yielded pair is
                 (tensor[seq_len], tensor[seq_len]) with the label shifted
                 right by one position.

    Usage::

        paths = sorted(glob.glob("data/processed/train_*.bin"))
        ds = ShardedDataset(paths, seq_len=2048)
        loader = DataLoader(ds, batch_size=32, num_workers=4)
        for x, y in loader:
            ...  # x, y: (batch, seq_len) int64 tensors
    """

    def __init__(
        self, shard_paths: list[str], seq_len: int, start_chunk: int = 0
    ) -> None:
        if not shard_paths:
            raise ValueError("shard_paths must not be empty")
        self.shard_paths = shard_paths
        self.seq_len = seq_len
        # Resumable cursor: on the FIRST pass after construction, skip this many
        # global chunks so a resumed run continues from where it was killed
        # rather than restarting at shard 0. Applied only once — subsequent
        # epochs iterate the full dataset (see _skip_done below).
        self.start_chunk = start_chunk
        self._skip_done = False

    def _chunks_in(self, path: str) -> int:
        """Number of (seq_len+1)-token windows in a shard, from file size only."""
        window = self.seq_len + 1
        return Path(path).stat().st_size // (np.dtype(np.uint16).itemsize * window)

    def __iter__(self):
        window = self.seq_len + 1  # seq_len inputs + 1 label
        # Only the first epoch after a resume skips; later epochs are full passes.
        remaining_skip = 0 if self._skip_done else self.start_chunk
        self._skip_done = True

        for path in self.shard_paths:
            n_chunks = self._chunks_in(path)
            if n_chunks == 0:
                logger.warning("Shard %s has fewer than %d tokens; skipping", path, window)
                continue
            # Skip whole shards cheaply (file-size math) until the cursor lands.
            if remaining_skip >= n_chunks:
                remaining_skip -= n_chunks
                continue
            start_i = remaining_skip
            remaining_skip = 0

            data = np.memmap(path, dtype=np.uint16, mode="r")
            for i in range(start_i, n_chunks):
                chunk = data[i * window : (i + 1) * window].astype(np.int64)
                x = torch.from_numpy(chunk[:-1])
                y = torch.from_numpy(chunk[1:])
                yield x, y

    def __len__(self) -> int:
        """Approximate total number of chunks across all shards.

        Uses file sizes to estimate without opening every shard. The result
        may differ by ±1 per shard due to partial last-chunk truncation.
        """
        window = self.seq_len + 1
        total = sum(
            Path(p).stat().st_size // (np.dtype(np.uint16).itemsize * window)
            for p in self.shard_paths
        )
        return total


def get_shard_paths(processed_dir: str, split: str) -> list[str]:
    """Return sorted paths to all .bin shards for a given split.

    Args:
        processed_dir: Directory containing shard files.
        split: "train" or "val".

    Returns:
        Sorted list of absolute shard paths.

    Raises:
        FileNotFoundError: If no shards are found.
    """
    pattern = str(Path(processed_dir) / f"{split}_*.bin")
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(
            f"No shards found for split '{split}' in {processed_dir!r}. "
            "Run scripts/prepare_data.py first."
        )
    return paths
