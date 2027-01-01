"""
Train a 32k byte-level BPE tokenizer on a sample of the raw corpus.

Usage:
    python scripts/train_tokenizer.py

What this does:
1. Reads the manifest to find all raw .txt files.
2. Selects a random tokenizer_train_fraction of files (default: all of them).
3. Trains a byte-level BPE tokenizer via HuggingFace `tokenizers`.
4. Saves the trained tokenizer to data/tokenizer/tokenizer.json.
5. Logs quality metrics: compression ratio, fertility (tokens/word), and
   the top-10 most frequent merges.

Why train on the whole corpus?
- TinyStories uses a deliberately small children's vocabulary: a 5% sample
  only yields ~25k BPE units, not enough to fill a 32k vocabulary. For large
  general-purpose corpora, lower ALM_DATA_TOKENIZER_TRAIN_FRACTION.

Why log compression ratio and fertility?
- Compression ratio (chars/token): higher = fewer tokens per sentence =
  shorter sequences = cheaper attention. Target: ≥ 3.5 on English prose.
- Fertility (tokens/word): lower = better. Target: ≤ 1.5 for common English.
  LLaMA-32k achieves ~1.3; our 32k should be similar on this corpus.
"""

import json
import logging
import random
import sys
import time
from pathlib import Path

from alm.config import DataConfig, TokenizerConfig
from alm.tokenizer import compression_ratio, decode, encode, save_tokenizer, train_tokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# A fixed held-out sample for reporting metrics after training.
_EVAL_TEXT = (
    "Once upon a time, there was a little girl named Lily. She loved to play in the garden "
    "with her cat. One sunny day, she found a beautiful flower and decided to give it to her "
    "mother. Her mother smiled and said thank you. Lily felt very happy."
)


def main() -> None:
    cfg = DataConfig()
    tok_cfg = TokenizerConfig()
    raw_dir = Path(cfg.raw_dir)

    manifest_path = raw_dir / "manifest.json"
    if not manifest_path.exists():
        logger.error("manifest.json not found in %s. Run scripts/download_data.py first.", raw_dir)
        return 1

    manifest = json.loads(manifest_path.read_text())
    logger.info(
        "Corpus: %s stories across %d files",
        f"{manifest['n_stories']:,}", manifest["n_files"],
    )

    all_txt = sorted(raw_dir.glob("tinystories_*.txt"))
    if not all_txt:
        logger.error("No .txt files found in %s. Run scripts/download_data.py first.", raw_dir)
        return 1

    n_train = max(1, int(len(all_txt) * cfg.tokenizer_train_fraction))
    random.seed(42)  # reproducible file selection
    train_files = random.sample(all_txt, n_train)
    train_files_str = [str(f) for f in sorted(train_files)]

    logger.info(
        "Training BPE tokenizer on %d / %d files (%.0f%% of corpus)…",
        n_train, len(all_txt), cfg.tokenizer_train_fraction * 100,
    )
    t0 = time.time()

    tok = train_tokenizer(
        files=train_files_str,
        vocab_size=tok_cfg.vocab_size,
        special_tokens=[tok_cfg.bos_token, tok_cfg.eos_token, tok_cfg.pad_token],
        min_frequency=tok_cfg.min_frequency,
    )

    elapsed = time.time() - t0
    logger.info("Training complete in %.0fs. Vocab size: %d", elapsed, tok.get_vocab_size())

    # ── Quality metrics ─────────────────────────────────────────────────
    ids = encode(tok, _EVAL_TEXT)
    ratio = compression_ratio(tok, _EVAL_TEXT)
    words = _EVAL_TEXT.split()
    fertility = len(ids) / len(words) if words else 0.0

    logger.info("Compression ratio (chars/token): %.2f  [target ≥ 3.5]", ratio)
    logger.info("Fertility (tokens/word):          %.2f  [target ≤ 1.5]", fertility)
    logger.info("Eval text (%d words) → %d tokens", len(words), len(ids))

    # Spot-check: decode should be exact round-trip
    decoded = decode(tok, ids)
    if decoded != _EVAL_TEXT:
        logger.warning("Round-trip decode mismatch on eval text!")
        logger.warning("  original: %r", _EVAL_TEXT[:80])
        logger.warning("  decoded:  %r", decoded[:80])
    else:
        logger.info("Round-trip decode: OK")

    # Special token IDs
    logger.info(
        "Special tokens: %s=%d  %s=%d  %s=%d",
        tok_cfg.bos_token, tok.token_to_id(tok_cfg.bos_token),
        tok_cfg.eos_token, tok.token_to_id(tok_cfg.eos_token),
        tok_cfg.pad_token, tok.token_to_id(tok_cfg.pad_token),
    )

    save_tokenizer(tok, tok_cfg.tokenizer_path)
    logger.info("Tokenizer saved to %s", tok_cfg.tokenizer_path)


if __name__ == "__main__":
    sys.exit(main())
