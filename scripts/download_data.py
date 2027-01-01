"""
Download the TinyStories corpus from HuggingFace and write it to data/raw/.

Usage:
    python scripts/download_data.py

What this does:
1. Streams the 'train' split of roneneldan/TinyStories using the datasets
   library. Streaming means the full dataset (~2 GB) is never downloaded
   at once; documents flow through in chunks.
2. Groups documents into files of STORIES_PER_FILE stories each. Each file
   is a plain UTF-8 text file with one story per line. This format lets
   the BpeTrainer in train_tokenizer.py read files directly without any
   parsing.
3. Writes a manifest (data/raw/manifest.json) recording the total story
   count and estimated token count for reproducibility.

Why 100k stories per file?
- The BpeTrainer accepts a list of file paths and reads them sequentially.
  Fewer, larger files are faster than many small ones (less file-open overhead).
  100k stories ≈ 25 MB per file — comfortably cacheable, not huge.

Why streaming=True?
- Avoids downloading the full 2 GB before processing begins. On a slow
  connection, the first file is ready in under 1 minute.
"""

import json
import logging
import sys
import time
from pathlib import Path

from datasets import load_dataset

from alm.config import DataConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

STORIES_PER_FILE = 100_000


def main() -> None:
    cfg = DataConfig()
    raw_dir = Path(cfg.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading TinyStories (streaming) from HuggingFace…")
    dataset = load_dataset("roneneldan/TinyStories", split="train", streaming=True)

    file_idx = 0
    story_count = 0
    buffer: list[str] = []
    t0 = time.time()

    for example in dataset:
        text: str = example["text"].strip()
        if not text:
            continue
        # Replace actual newlines within a story with a space so that one
        # line == one story invariant holds.
        buffer.append(text.replace("\n", " "))
        story_count += 1

        if len(buffer) >= STORIES_PER_FILE:
            _flush(buffer, raw_dir, file_idx)
            file_idx += 1
            buffer = []
            elapsed = time.time() - t0
            logger.info(
                "Written %d stories across %d files in %.0fs",
                story_count, file_idx, elapsed,
            )

    if buffer:
        _flush(buffer, raw_dir, file_idx)
        file_idx += 1

    # Rough estimate: TinyStories averages ~240 tokens/story with a 32k BPE
    estimated_tokens = story_count * 240
    manifest = {
        "dataset": "roneneldan/TinyStories",
        "split": "train",
        "n_stories": story_count,
        "n_files": file_idx,
        "estimated_tokens": estimated_tokens,
    }
    (raw_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    elapsed = time.time() - t0
    logger.info(
        "Done. %d stories → %d files in %.0fs. Estimated tokens: %s",
        story_count, file_idx, elapsed, f"{estimated_tokens:,}",
    )


def _flush(stories: list[str], raw_dir: Path, file_idx: int) -> None:
    out = raw_dir / f"tinystories_{file_idx:04d}.txt"
    out.write_text("\n".join(stories), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
