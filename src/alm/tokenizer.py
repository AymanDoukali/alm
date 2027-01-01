"""
Byte-level BPE tokenizer — thin wrappers around HuggingFace `tokenizers`.

Why byte-level BPE?
- Initial vocabulary = 256 possible byte values → no UNK token; every UTF-8
  string is encodeable.
- BPE iteratively merges the most frequent adjacent byte pair until vocab_size
  is reached, building sub-word units suited to the training corpus.
- Alternative (word-level): huge vocabulary, OOV problem.
- Alternative (char-level): no OOV, but long sequences and no sub-word sharing.
- GPT-2 popularised byte-level BPE; LLaMA's SentencePiece BPE is equivalent
  in practice. We use the HuggingFace `tokenizers` Rust implementation which
  processes ~1M tokens/sec on CPU.

These functions are the sole interface to the tokenizer throughout the project.
Scripts and tests import from here, never from `tokenizers` directly, so a
tokenizer library swap would only require changes in this file.
"""

import logging
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

logger = logging.getLogger(__name__)


def train_tokenizer(
    files: list[str],
    vocab_size: int,
    special_tokens: list[str],
    min_frequency: int = 2,
) -> Tokenizer:
    """Train a byte-level BPE tokenizer on the given text files.

    Args:
        files: Paths to plain-text training files (one document per line or
               free-form; the pre-tokenizer handles splitting).
        vocab_size: Target vocabulary size including special tokens.
        special_tokens: List of special token strings (e.g. ["<|bos|>", ...]).
                        These are added first and will always be present
                        regardless of corpus frequency.
        min_frequency: Minimum pair frequency required to trigger a merge.

    Returns:
        Trained Tokenizer object. Call `.save(path)` to persist.
    """
    tok = Tokenizer(BPE())
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    # add_prefix_space=False: don't insert a space before the first token.
    # GPT-2 uses True (so "dog" and " dog" have different encodings); for
    # a model that sees EOS-separated documents, False is cleaner.

    # ByteLevelDecoder reverses the Ġ (U+0120) prefix markers that
    # ByteLevel inserts to represent spaces, restoring the original text.
    # Without this, decode() returns tokens concatenated with raw prefixes.
    tok.decoder = ByteLevelDecoder()

    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=special_tokens,
        min_frequency=min_frequency,
        show_progress=True,
    )
    tok.train(files, trainer)
    logger.info("Trained tokenizer: vocab_size=%d", tok.get_vocab_size())
    return tok


def load_tokenizer(path: str) -> Tokenizer:
    """Load a previously saved tokenizer from disk."""
    tok = Tokenizer.from_file(path)
    logger.debug("Loaded tokenizer from %s (vocab_size=%d)", path, tok.get_vocab_size())
    return tok


def save_tokenizer(tok: Tokenizer, path: str) -> None:
    """Save tokenizer to disk, creating parent directories as needed."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tok.save(path)
    logger.info("Saved tokenizer to %s", path)


def encode(tok: Tokenizer, text: str) -> list[int]:
    """Encode a string to a list of token IDs."""
    return tok.encode(text).ids


def decode(tok: Tokenizer, ids: list[int]) -> str:
    """Decode a list of token IDs back to a string."""
    return tok.decode(ids)


def compression_ratio(tok: Tokenizer, text: str) -> float:
    """Characters per token — higher means the tokenizer is more efficient."""
    n_tokens = len(encode(tok, text))
    return len(text) / n_tokens if n_tokens > 0 else 0.0
