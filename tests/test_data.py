"""
Tests for src/alm/data.py.

All tests use synthetic numpy uint16 arrays written to tmp_path — no
tokenizer, no corpus download, no internet required.

What we're guarding against:
- Wrong chunk shape (would silently corrupt all loss computations)
- Label not being shifted right by 1 (model would learn to copy, not predict)
- Partial last chunk not being dropped (would pad with zeros = ID 0 = BOS,
  corrupting the loss on the final batch)
- Empty shard list crashing without a clear error message
- get_shard_paths returning paths in inconsistent order across OSes
"""

import glob

import numpy as np
import pytest
import torch

from alm.data import ShardedDataset, get_shard_paths


def _write_shard(path, n_tokens: int, start: int = 0) -> np.ndarray:
    """Write n_tokens sequential uint16 values starting from `start` to path."""
    data = np.arange(start, start + n_tokens, dtype=np.uint16)
    data.tofile(path)
    return data


class TestShardedDataset:
    def test_chunk_shapes(self, tmp_path):
        """Every yielded (x, y) pair must be exactly (seq_len,) int64 tensors."""
        shard = tmp_path / "train_00.bin"
        _write_shard(shard, n_tokens=1000)
        ds = ShardedDataset([str(shard)], seq_len=32)
        for x, y in ds:
            assert x.shape == (32,), f"x.shape={x.shape}"
            assert y.shape == (32,), f"y.shape={y.shape}"
            assert x.dtype == torch.int64
            assert y.dtype == torch.int64

    def test_label_shifted_right_by_one(self, tmp_path):
        """y[j] == x[j+1] for all j < seq_len-1 (next-token prediction).

        Note: y[-1] is the token *after* x[-1] in the shard, not a circular
        wrap — so torch.roll(-1) would produce the wrong value at position -1.
        We verify the interior shift only, which is the property that matters.
        """
        shard = tmp_path / "train_00.bin"
        _write_shard(shard, n_tokens=100)
        ds = ShardedDataset([str(shard)], seq_len=32)
        for x, y in ds:
            # Check x[1:] == y[:-1]: every position except the boundary
            assert torch.equal(x[1:], y[:-1])
            break

    def test_partial_chunk_dropped(self, tmp_path):
        """floor(n_tokens / (seq_len + 1)) complete chunks should be yielded."""
        shard = tmp_path / "train_00.bin"
        seq_len = 32
        n_tokens = 100  # 100 / 33 = 3.03 → 3 complete chunks
        _write_shard(shard, n_tokens=n_tokens)
        ds = ShardedDataset([str(shard)], seq_len=seq_len)
        chunks = list(ds)
        expected = n_tokens // (seq_len + 1)
        assert len(chunks) == expected, (
            f"Expected {expected} chunks for {n_tokens} tokens at seq_len={seq_len}, "
            f"got {len(chunks)}"
        )

    def test_multiple_shards(self, tmp_path):
        """Dataset should iterate over all shards in order."""
        seq_len = 8
        n_tokens = 90  # 90 // 9 = 10 chunks per shard
        shard1 = tmp_path / "train_00.bin"
        shard2 = tmp_path / "train_01.bin"
        _write_shard(shard1, n_tokens=n_tokens, start=0)
        _write_shard(shard2, n_tokens=n_tokens, start=1000)
        ds = ShardedDataset([str(shard1), str(shard2)], seq_len=seq_len)
        chunks = list(ds)
        assert len(chunks) == 20  # 10 from each shard

    def test_empty_shard_list_raises(self):
        with pytest.raises(ValueError, match="shard_paths must not be empty"):
            ShardedDataset([], seq_len=32)

    def test_len_approximation(self, tmp_path):
        """__len__ should return the correct chunk count (within ±1 per shard)."""
        seq_len = 32
        n_tokens = 1000
        shard = tmp_path / "train_00.bin"
        _write_shard(shard, n_tokens=n_tokens)
        ds = ShardedDataset([str(shard)], seq_len=seq_len)
        expected = n_tokens // (seq_len + 1)
        assert abs(len(ds) - expected) <= 1

    def test_shard_smaller_than_window_is_skipped(self, tmp_path, caplog):
        """A shard with fewer tokens than seq_len+1 should be skipped with a warning."""
        import logging

        shard = tmp_path / "train_00.bin"
        _write_shard(shard, n_tokens=10)  # 10 < seq_len+1=33
        ds = ShardedDataset([str(shard)], seq_len=32)
        with caplog.at_level(logging.WARNING, logger="alm.data"):
            chunks = list(ds)
        assert len(chunks) == 0
        assert any("skipping" in r.message.lower() for r in caplog.records)


class TestResumableCursor:
    """start_chunk lets a resumed run continue the data stream exactly where a
    killed run left off, rather than restarting from shard 0."""

    def test_start_chunk_skips_correct_count(self, tmp_path):
        seq_len = 8
        n_tokens = 90  # 10 chunks per shard
        s1 = tmp_path / "train_00.bin"; _write_shard(s1, n_tokens, start=0)
        s2 = tmp_path / "train_01.bin"; _write_shard(s2, n_tokens, start=1000)
        full = list(ShardedDataset([str(s1), str(s2)], seq_len=seq_len))
        # Skip the first 7 chunks; the remainder must equal the tail of a full pass.
        skipped = list(ShardedDataset([str(s1), str(s2)], seq_len=seq_len, start_chunk=7))
        assert len(skipped) == len(full) - 7
        for a, b in zip(skipped, full[7:]):
            assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])

    def test_start_chunk_across_shard_boundary(self, tmp_path):
        """Skipping past a whole shard must land at the right offset in the next."""
        seq_len = 8
        n_tokens = 90  # 10 chunks per shard
        s1 = tmp_path / "train_00.bin"; _write_shard(s1, n_tokens, start=0)
        s2 = tmp_path / "train_01.bin"; _write_shard(s2, n_tokens, start=1000)
        full = list(ShardedDataset([str(s1), str(s2)], seq_len=seq_len))
        # 13 > 10 chunks in shard 1, so this lands 3 chunks into shard 2.
        skipped = list(ShardedDataset([str(s1), str(s2)], seq_len=seq_len, start_chunk=13))
        assert len(skipped) == len(full) - 13
        assert torch.equal(skipped[0][0], full[13][0])

    def test_skip_applies_only_on_first_epoch(self, tmp_path):
        """The second pass over the dataset is a FULL pass (no skip)."""
        seq_len = 8
        n_tokens = 90
        s1 = tmp_path / "train_00.bin"; _write_shard(s1, n_tokens, start=0)
        ds = ShardedDataset([str(s1)], seq_len=seq_len, start_chunk=4)
        first = list(ds)   # skips 4
        second = list(ds)  # full pass
        assert len(first) == 10 - 4
        assert len(second) == 10


class TestGetShardPaths:
    def test_returns_sorted_paths(self, tmp_path):
        processed = tmp_path / "processed"
        processed.mkdir()
        for i in [2, 0, 1]:
            (processed / f"train_{i:02d}.bin").write_bytes(b"")
        paths = get_shard_paths(str(processed), "train")
        names = [p.split("/")[-1].split("\\")[-1] for p in paths]
        assert names == ["train_00.bin", "train_01.bin", "train_02.bin"]

    def test_split_filter(self, tmp_path):
        processed = tmp_path / "processed"
        processed.mkdir()
        (processed / "train_00.bin").write_bytes(b"")
        (processed / "val_00.bin").write_bytes(b"")
        train_paths = get_shard_paths(str(processed), "train")
        val_paths = get_shard_paths(str(processed), "val")
        assert len(train_paths) == 1
        assert len(val_paths) == 1
        assert "train" in train_paths[0]
        assert "val" in val_paths[0]

    def test_missing_split_raises(self, tmp_path):
        processed = tmp_path / "processed"
        processed.mkdir()
        with pytest.raises(FileNotFoundError, match="prepare_data"):
            get_shard_paths(str(processed), "train")
