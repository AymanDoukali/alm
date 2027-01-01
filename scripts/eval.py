"""
scripts/eval.py — Compute perplexity of ALM on a val (or train) shard.

Usage examples:
    # Random-init baseline (no checkpoint):
    python scripts/eval.py

    # Smoke test (fast, ~2 min on CPU):
    python scripts/eval.py --max-batches 32

    # Evaluate a trained checkpoint:
    python scripts/eval.py --checkpoint checkpoints/step_50000.pt

    # Full val set on GPU:
    ALM_EVAL_BATCH_SIZE=16 python scripts/eval.py --checkpoint ...

What this script measures
─────────────────────────
Perplexity = exp(mean NLL) where NLL is the per-token cross-entropy loss
averaged over all tokens in the val set. For a randomly-initialised model
the loss ≈ ln(vocab_size) ≈ 10.37 nats, so perplexity ≈ 32,000. After
training we target ≤ 20 perplexity on the TinyStories val set.

Output
──────
Prints results to stdout and writes a JSON file to results/eval_<tag>.json.
The JSON includes all config fields so runs are self-documenting.
"""

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

# Add src/ to path so we can import alm without installing in editable mode
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from alm.config import DataConfig, EvalConfig, ModelConfig
from alm.data import get_shard_paths
from alm.evaluation import evaluate
from alm.model import ALM

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)


# ── Argument parsing ──────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate ALM perplexity on a data split.")
    p.add_argument(
        "--split",
        default="val",
        choices=["train", "val"],
        help="Which shard split to evaluate on (default: val).",
    )
    p.add_argument(
        "--checkpoint",
        default=None,
        type=str,
        help="Path to a checkpoint .pt file. Omit to use random init (baseline).",
    )
    p.add_argument(
        "--max-batches",
        default=0,
        type=int,
        help=(
            "Stop after this many batches. 0 = run on the full split. "
            "Use 32 for a fast smoke test (~262k tokens)."
        ),
    )
    p.add_argument(
        "--batch-size",
        default=0,
        type=int,
        help="Override EvalConfig.batch_size for this run.",
    )
    p.add_argument(
        "--out",
        default=None,
        type=str,
        help="Output JSON path. Default: results/eval_<tag>.json",
    )
    return p.parse_args()


# The evaluation core now lives in alm.evaluation.evaluate (imported above) so
# the training loop's inline eval and this CLI report identical numbers.


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    # Load configs (env vars and .env override defaults)
    model_cfg = ModelConfig()
    data_cfg = DataConfig()
    eval_cfg = EvalConfig()

    # CLI overrides
    batch_size = args.batch_size if args.batch_size > 0 else eval_cfg.batch_size
    max_batches = args.max_batches if args.max_batches > 0 else eval_cfg.max_batches

    # Device selection
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    # Build model
    logger.info("Building ALM (vocab=%d, n_layers=%d, d_model=%d)…",
                model_cfg.vocab_size, model_cfg.n_layers, model_cfg.d_model)
    model = ALM(model_cfg).to(device)
    n_params = model.count_params()
    logger.info("Parameters: %s", f"{n_params:,}")

    # Checkpoint tag for output filename
    checkpoint_tag = "random_init"

    if args.checkpoint is not None:
        ckpt_path = Path(args.checkpoint)
        if not ckpt_path.exists():
            logger.error("Checkpoint not found: %s", ckpt_path)
            sys.exit(1)
        logger.info("Loading checkpoint: %s", ckpt_path)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        checkpoint_tag = ckpt_path.stem
        logger.info("Checkpoint loaded. Step: %s", ckpt.get("step", "unknown"))
    else:
        logger.info("No checkpoint — evaluating random-init model (baseline).")

    # Data
    try:
        shard_paths = get_shard_paths(data_cfg.processed_dir, args.split)
    except (FileNotFoundError, ValueError) as e:
        logger.error("Could not find shard files: %s", e)
        sys.exit(1)
    logger.info("Split '%s': %d shard(s)", args.split, len(shard_paths))

    if max_batches > 0:
        est_tokens = max_batches * batch_size * model_cfg.max_seq_len
        logger.info(
            "Smoke-test mode: running %d batches (~%s tokens)",
            max_batches, f"{est_tokens:,}",
        )

    # Run evaluation
    results = evaluate(
        model=model,
        shard_paths=shard_paths,
        seq_len=model_cfg.max_seq_len,
        batch_size=batch_size,
        max_batches=max_batches,
        device=device,
    )

    # Attach metadata
    results.update({
        "split": args.split,
        "checkpoint": checkpoint_tag,
        "model_params": n_params,
        "model_cfg": {
            "vocab_size": model_cfg.vocab_size,
            "n_layers": model_cfg.n_layers,
            "d_model": model_cfg.d_model,
            "n_heads": model_cfg.n_heads,
            "n_kv_heads": model_cfg.n_kv_heads,
        },
        "smoke_test": max_batches > 0,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })

    # Print summary
    print("\n" + "=" * 55)
    print(f"  Split:       {results['split']}")
    print(f"  Checkpoint:  {results['checkpoint']}")
    print(f"  Tokens:      {results['n_tokens']:,}")
    print(f"  Loss (nats): {results['mean_loss_nats']:.4f}")
    print(f"  Perplexity:  {results['perplexity']:.1f}")
    print(f"  Time:        {results['elapsed_s']:.1f}s")
    if results["smoke_test"]:
        print("  [!] Smoke test -- not a full eval")
    print("=" * 55 + "\n")

    # Save JSON
    out_path = args.out
    if out_path is None:
        tag = f"{args.split}_{checkpoint_tag}"
        if max_batches > 0:
            tag += f"_smoke{max_batches}"
        out_path = Path(eval_cfg.results_dir) / f"eval_{tag}.json"

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    logger.info("Results saved to %s", out_path)


if __name__ == "__main__":
    main()
