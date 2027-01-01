"""
Tests for src/alm/tokenizer.py.

All tests use a tiny in-memory corpus written to a tmp_path fixture — no
internet access, no external data required. The tokenizer is trained fresh
in each fixture so tests are hermetic and fast (~1s total).

What we're guarding against:
- vocab_size not matching what was requested (would silently corrupt the
  embedding table if the saved tokenizer is loaded with the wrong size)
- Round-trip encode→decode breaking (would make any loss metric meaningless)
- Special tokens missing (BOS/EOS logic in training scripts would be broken)
- Save/load not being idempotent (loading a different tokenizer than trained)
"""

import pytest

from alm.config import TokenizerConfig
from alm.tokenizer import (
    compression_ratio,
    decode,
    encode,
    load_tokenizer,
    save_tokenizer,
    train_tokenizer,
)

# A small but diverse corpus: mixed case, punctuation, numbers, newlines.
# 30 sentences ≈ 1.5k characters — enough to train a 300-vocab BPE tokenizer.
_CORPUS = [
    "The quick brown fox jumps over the lazy dog.",
    "Once upon a time, in a land far away, there lived a clever fox.",
    "She sells seashells by the seashore every single summer.",
    "To be or not to be, that is the question.",
    "All that glitters is not gold; often have you heard that told.",
    "The cat sat on the mat and looked at the hat.",
    "A stitch in time saves nine people who forgot to sew.",
    "Early to bed and early to rise makes a person healthy.",
    "It was the best of times, it was the worst of times.",
    "Call me Ishmael. Some years ago I decided to go to sea.",
    "In the beginning God created the heavens and the earth.",
    "It is a truth universally acknowledged that a man wants a wife.",
    "Happy families are all alike; every unhappy family is unhappy.",
    "The sky above the port was the color of television.",
    "Midway upon the journey of our life I came to myself in dark woods.",
    "The man in the black coat sat in the corner of the coffee shop.",
    "She opened the door and stepped into the bright morning sunshine.",
    "He ran as fast as he could but could not catch the train.",
    "The children played happily in the park all afternoon long.",
    "Numbers: 1 2 3 42 100 999 3.14 2.718",
    "Punctuation: comma, period. exclamation! question? colon: semicolon;",
    "Mixed: CamelCase, snake_case, ALL_CAPS, kebab-case.",
    "Newline handling is important for document boundaries.",
    "Each document in the corpus is separated by an EOS token.",
    "The tokenizer must handle all ASCII characters without UNK.",
    "Special characters: @#$%^&*()_+-=[]{}|;':\",./<>?",
    "Unicode edge case: café, naïve, résumé, Ångström.",
    "Repetition repetition repetition repetition repetition.",
    "Short.",
    "A.",
]

_SMALL_VOCAB = 300  # Fast to train; enough to cover our corpus


@pytest.fixture(scope="module")
def trained_tok(tmp_path_factory):
    """Train a fresh byte-level BPE tokenizer on _CORPUS. Module-scoped so it
    is only trained once across all tests in this file."""
    corpus_file = tmp_path_factory.mktemp("corpus") / "corpus.txt"
    # Repeat the corpus 20× so BPE has enough pair frequency to reach 300 merges.
    # A single pass of 30 sentences (~1.5k chars) only yields ~261 unique byte
    # pairs; 20× (~30k chars) provides enough frequency to hit the target exactly.
    corpus_file.write_text("\n".join(_CORPUS * 20), encoding="utf-8")
    cfg = TokenizerConfig(vocab_size=_SMALL_VOCAB)
    return train_tokenizer(
        files=[str(corpus_file)],
        vocab_size=cfg.vocab_size,
        special_tokens=[cfg.bos_token, cfg.eos_token, cfg.pad_token],
        min_frequency=cfg.min_frequency,
    )


class TestTrainTokenizer:
    def test_vocab_size_exact(self, trained_tok):
        """BpeTrainer must produce exactly the requested vocabulary size."""
        assert trained_tok.get_vocab_size() == _SMALL_VOCAB

    def test_special_tokens_present(self, trained_tok):
        cfg = TokenizerConfig(vocab_size=_SMALL_VOCAB)
        for token in [cfg.bos_token, cfg.eos_token, cfg.pad_token]:
            tid = trained_tok.token_to_id(token)
            assert tid is not None, f"Special token {token!r} missing from vocabulary"

    def test_special_tokens_have_low_ids(self, trained_tok):
        """Special tokens are added first, so they should have IDs 0, 1, 2."""
        cfg = TokenizerConfig(vocab_size=_SMALL_VOCAB)
        for token in [cfg.bos_token, cfg.eos_token, cfg.pad_token]:
            tid = trained_tok.token_to_id(token)
            assert tid < 10, (
                f"Special token {token!r} has unexpectedly high ID {tid}; "
                "it may not have been registered before BPE merges"
            )


class TestEncodeDecodeRoundTrip:
    def test_ascii_round_trip(self, trained_tok):
        text = "Hello world, this is a test."
        assert decode(trained_tok, encode(trained_tok, text)) == text

    def test_empty_string(self, trained_tok):
        assert decode(trained_tok, encode(trained_tok, "")) == ""

    def test_unicode_round_trip(self, trained_tok):
        text = "café résumé naïve"
        assert decode(trained_tok, encode(trained_tok, text)) == text

    def test_no_unk_on_ascii(self, trained_tok):
        """Byte-level BPE can encode any byte; UNK should never appear."""
        ids = encode(trained_tok, "abcdefghijklmnopqrstuvwxyz0123456789")
        unk_id = trained_tok.token_to_id("<unk>")
        # unk_id may be None (no UNK registered) or a valid ID; either way
        # it must not appear in the encoded output.
        if unk_id is not None:
            assert unk_id not in ids, "UNK appeared in byte-level BPE output"

    def test_encode_returns_list_of_ints(self, trained_tok):
        ids = encode(trained_tok, "test")
        assert isinstance(ids, list)
        assert all(isinstance(i, int) for i in ids)

    def test_encode_non_empty_for_non_empty_input(self, trained_tok):
        assert len(encode(trained_tok, "hello")) > 0


class TestSaveLoad:
    def test_save_load_round_trip(self, trained_tok, tmp_path):
        path = str(tmp_path / "tok.json")
        save_tokenizer(trained_tok, path)
        tok2 = load_tokenizer(path)
        # Same encoding on an unseen sentence
        sentence = "The fox jumped over the fence."
        assert encode(trained_tok, sentence) == encode(tok2, sentence)

    def test_save_creates_parent_dirs(self, trained_tok, tmp_path):
        deep_path = str(tmp_path / "nested" / "dir" / "tok.json")
        save_tokenizer(trained_tok, deep_path)
        tok2 = load_tokenizer(deep_path)
        assert tok2.get_vocab_size() == _SMALL_VOCAB

    def test_vocab_size_preserved_after_load(self, trained_tok, tmp_path):
        path = str(tmp_path / "tok.json")
        save_tokenizer(trained_tok, path)
        tok2 = load_tokenizer(path)
        assert tok2.get_vocab_size() == trained_tok.get_vocab_size()


class TestCompressionRatio:
    def test_ratio_greater_than_one(self, trained_tok):
        """A reasonable tokenizer should compress: chars/token > 1."""
        ratio = compression_ratio(trained_tok, "The quick brown fox")
        assert ratio > 1.0, f"Compression ratio {ratio:.2f} ≤ 1 — tokenizer may be broken"

    def test_ratio_empty_string(self, trained_tok):
        assert compression_ratio(trained_tok, "") == 0.0
