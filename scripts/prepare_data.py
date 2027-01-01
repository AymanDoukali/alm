"""
Tokenize the raw corpus and chunk it into uint16 binary shards.

Usage:
    python scripts/prepare_data.py

What this does:
1. Shuffles all raw story files (document-level shuffle, not token-level).
2. Reserves val_fraction (default 0.5%) of documents for validation.
3. Tokenizes each document with the trained tokenizer, prepending BOS
   and appending EOS. Documents are concatenated into one long token stream.
4. Writes the token stream into fixed-size uint16 .bin shards of shard_size
   tokens (default 10M tokens ≈ 20 MB each).
5. Logs total token counts, shard stats, and tokens-per-second throughput.

Key design decisions explained:

Why uint16?
  Our vocab_size = 32000 fits in uint16 (range 0–65535). This saves 50%
  disk space and memory versus int32, and halves the memmap read time
  during training.

Why pre-chunk to (seq_len + 1) boundaries?
  We don't: shards store raw token streams. ShardedDataset in data.py
  handles the chunking at load time. This makes it trivial to change
  seq_len without re-running prepare_data.py — just change ModelConfig
  and restart training.

Why shuffle at document level?
  Shuffling individual tokens would break intra-document coherence
  (the model would see half a sentence, then a sentence from a different
  story, then the other half). Shuffling documents preserves the narrative
  flow within each story while randomising the order the model sees them.
  This is the standard approach (nanoGPT, LLaMA pretraining).

Why prepend BOS per document?
  The model needs a signal that a new document is starting. BOS acts as
  this reset token. EOS acts as the separator between documents in the
  concatenated stream, letting the model learn where documents end. Both
  practices are standard in decoder-only LM pretraining.
"""

import json
import logging
import random
import sys
import time
from pathlib import Path

import numpy as np

from alm.config import DataConfig, ModelConfig, TokenizerConfig
from alm.tokenizer import encode, load_tokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    model_cfg = ModelConfig()
    data_cfg = DataConfig()
    tok_cfg = TokenizerConfig()

    raw_dir = Path(data_cfg.raw_dir)
    out_dir = Path(data_cfg.processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok_path = tok_cfg.tokenizer_path
    if not Path(tok_path).exists():
        logger.error("Tokenizer not found at %s. Run scripts/train_tokenizer.py first.", tok_path)
        return 1

    tok = load_tokenizer(tok_path)
    bos_id = tok.token_to_id(tok_cfg.bos_token)
    eos_id = tok.token_to_id(tok_cfg.eos_token)
    logger.info("Loaded tokenizer (vocab_size=%d, bos=%d, eos=%d)", tok.get_vocab_size(), bos_id, eos_id)

    all_txt = sorted(raw_dir.glob("tinystories_*.txt"))
    if not all_txt:
        logger.error("No .txt files in %s. Run scripts/download_data.py first.", raw_dir)
        return 1

    random.seed(42)
    random.shuffle(all_txt)

    n_val_files = max(1, int(len(all_txt) * data_cfg.val_fraction))
    val_files = all_txt[:n_val_files]
    train_files = all_txt[n_val_files:]
    logger.info(
        "Split: %d train files / %d val files (%.1f%% val)",
        len(train_files), len(val_files), data_cfg.val_fraction * 100,
    )

    for split, files in [("train", train_files), ("val", val_files)]:
        _write_split(split, files, out_dir, tok, bos_id, eos_id, data_cfg.shard_size)

    logger.info("Preparation complete. Shards written to %s", out_dir)


def _write_split(
    split: str,
    files: list[Path],
    out_dir: Path,
    tok,
    bos_id: int,
    eos_id: int,
    shard_size: int,
) -> None:
    """Tokenize all files and write them into shard_size-token uint16 shards."""
    shard_idx = 0
    shard: list[int] = []
    total_tokens = 0
    t0 = time.time()
    tokens_per_doc: list[int] = []

    def _flush_shard() -> None:
        nonlocal shard_idx
        out_path = out_dir / f"{split}_{shard_idx:04d}.bin"
        arr = np.array(shard, dtype=np.uint16)
        arr.tofile(out_path)
        logger.info("  wrote %s (%s tokens)", out_path.name, f"{len(arr):,}")
        shard_idx += 1

    for file in files:
        for line in file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            ids = [bos_id] + encode(tok, line) + [eos_id]
            tokens_per_doc.append(len(ids))
            shard.extend(ids)
            total_tokens += len(ids)

            while len(shard) >= shard_size:
                # Flush exactly shard_size tokens; keep the remainder.
                _flush_shard()
                shard = shard[shard_size:]

    if shard:
        _flush_shard()

    elapsed = time.time() - t0
    stats = {
        "split": split,
        "total_tokens": total_tokens,
        "n_shards": shard_idx,
        "tokens_per_doc_mean": round(sum(tokens_per_doc) / len(tokens_per_doc), 1) if tokens_per_doc else 0,
        "tokens_per_doc_max": max(tokens_per_doc) if tokens_per_doc else 0,
        "throughput_tok_per_sec": round(total_tokens / elapsed) if elapsed > 0 else 0,
    }
    stats_path = out_dir / f"{split}_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2))

    logger.info(
        "[%s] %s tokens → %d shards in %.0fs (%.0f tok/s)",
        split,
        f"{total_tokens:,}",
        shard_idx,
        elapsed,
        stats["throughput_tok_per_sec"],
    )
    logger.info(
        "[%s] tokens/doc: mean=%.1f, max=%d",
        split, stats["tokens_per_doc_mean"], stats["tokens_per_doc_max"],
    )


if __name__ == "__main__":
    sys.exit(main())
