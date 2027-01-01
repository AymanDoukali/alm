# ALM: a 50M-parameter language model built from scratch

A small English decoder-only transformer taken through the whole lifecycle:
**custom tokenizer → architecture → training → evaluation → 4-bit quantization →
CPU inference**. The model, data pipeline and training loop are written in plain
PyTorch, and the full training run cost about **$5.50** of cloud GPU time.

| | |
|---|---|
| Parameters | 50,213,376 |
| Training data | TinyStories, ~1B tokens (~2.2 epochs) |
| Training | 6.9 h on a single NVIDIA L4 |
| Validation perplexity | **3.71** on 4.39M held-out tokens (random init: ~34,500) |
| Deployable size | **36.5 MB** (GGUF, Q4_K_M) |
| CPU generation speed | ~571 tokens/s (desktop x86, 4 threads) |

![Web demo: generated tokens tinted by model confidence](web/demo.png)

A sample from the 4-bit model on CPU (temperature 0.7, top-p 0.9):

> **Prompt:** Once upon a time, there was a little girl named Lily.
>
> **Continuation:** One day, Lily and her mom were walking in the park when they
> saw a stranger. Lily's mom stopped and asked, "Excuse me, do you want to talk
> to the stranger?" The stranger replied, "Yes, I want to talk to you!" […]

This is a base model trained on children's stories. It continues text fluently,
but it does not follow instructions and its logic is shaky, as the sample shows.

## Architecture

```mermaid
flowchart TD
    A[Token IDs] --> B[Embedding 32k x 512]
    B --> C
    subgraph C [Transformer block x 12]
        direction TB
        D[RMSNorm] --> E[GQA attention + RoPE]
        E -->|residual| F[RMSNorm]
        F --> G[SwiGLU feed-forward]
    end
    C -->|residual| H[Final RMSNorm]
    H --> I[Output projection, tied to embedding]
    I --> J[Next-token logits]
```

| Choice | Value | Reason |
|---|---|---|
| Tokenizer | Byte-level BPE, 32k | No unknown tokens; vocabulary fitted to the corpus |
| Width / depth | `d_model` 512, 12 layers | Sized for a ~50M parameter budget |
| Attention | 8 query heads, 2 KV heads (GQA) | 4x smaller KV cache than multi-head attention |
| Positions | RoPE, context 2048 | No learned position table |
| Feed-forward | SwiGLU, `d_ff` 1408 | Gated MLP, as in LLaMA-class models |
| Normalization | RMSNorm, pre-norm | Cheaper than LayerNorm |
| Embeddings | Tied input/output | Saves 16.4M parameters |

The parameter count is derived line by line in [`config.py`](src/alm/config.py).

## Pipeline

```mermaid
flowchart LR
    A[TinyStories] --> B[BPE tokenizer] --> C[uint16 shards]
    C --> D[Training on Modal] --> E[best.pt]
    E --> F[HF Llama export<br>logit parity check] --> G[GGUF f16] --> H[GGUF Q4_K_M] --> I[CPU inference]
```

## Results

![Training loss, validation perplexity and learning-rate schedule](assets/training_curves.png)

AdamW, linear warmup then cosine decay, bf16 mixed precision, effective batch of
262k tokens per step through gradient accumulation, 3,800 steps.

**Quantization cost** (llama.cpp, same ~45k-token corpus, context 512):

| Model | Size | Perplexity |
|---|---|---|
| GGUF f16 | 101.6 MB | 6.41 |
| GGUF Q4_K_M | 36.5 MB | 6.51 (+1.5%) |

These two numbers are only comparable with each other. They use a different text
slice and context length than the 3.71 validation score.

## Engineering notes

- **RoPE conventions differ between implementations.** This model pairs adjacent
  dimensions (Meta style), while Hugging Face Llama pairs the two halves of each
  head. Exporting requires permuting the `q_proj` and `k_proj` rows.
  [`convert_to_hf.py`](scripts/convert_to_hf.py) does this and refuses to save
  unless the logits match (measured max difference: 7.9e-6).
- **GPU choice matters more than hourly price.** A T4 has no bf16 tensor cores
  and measured ~4,700 tokens/s on this model. An L4 reached ~40,000.
- **Runs are resumable.** Checkpoints are written atomically and hold model,
  optimizer, scheduler, step, RNG states and config. A test checks that a resumed
  run matches an uninterrupted one.

## Getting started

Requires Python 3.10+.

```bash
git clone https://github.com/AymanDoukali/alm.git
cd alm
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

Trained weights are not included in this repository. The steps below rebuild them.

### 1. Prepare the data

```bash
python scripts/download_data.py      # TinyStories from Hugging Face
python scripts/train_tokenizer.py    # 32k byte-level BPE
python scripts/prepare_data.py       # tokenized uint16 shards
```

### 2. Train

Check the loop on CPU first on one fixed batch with a tiny model (the loss should
fall steadily):

```bash
python scripts/train.py --tiny --overfit-steps 200 --batch-size 4 --seq-len 128
```

Then train the full model on [Modal](https://modal.com):

```bash
pip install -e ".[deploy]"
modal setup
modal run scripts/train_modal.py::upload_data
modal run --detach scripts/train_modal.py::train --gpu L4 --max-steps 3800 \
    --batch-size 8 --grad-accum 16 --checkpoint-every 400
modal run scripts/train_modal.py::evaluate_checkpoint
modal volume get alm-vol checkpoints/best.pt models/best.pt
```

To resume an interrupted run, repeat the training command with
`--resume /vol/checkpoints/latest.pt`.

### 3. Export and quantize

```bash
pip install -e ".[export]"
python scripts/convert_to_hf.py --checkpoint models/best.pt --out models/alm-hf
python scripts/export_gguf.py --llama-cpp <llama.cpp repo> --llama-bin <llama.cpp binaries>
```

llama.cpp has to be told about the custom tokenizer once. The steps are described
at the top of [`export_gguf.py`](scripts/export_gguf.py).

### 4. Run the web demo

```bash
pip install -e ".[demo]"
python -m uvicorn web.server:app --port 8000
```

`llama-cpp-python` may compile from source, which needs a C/C++ compiler.

Open <http://localhost:8000>. The demo streams tokens and shows the model's
next-token probabilities at each step. See [`web/README.md`](web/README.md).

## Project layout

```
src/alm/     model, config, tokenizer, data loading, training and eval utilities
scripts/     data preparation, training (local and Modal), evaluation, export
tests/       tokenizer, data pipeline, model and checkpoint tests
web/         local FastAPI demo
data/*.dvc   DVC pointers recording the dataset versions (no public remote)
```

Every setting lives in [`config.py`](src/alm/config.py) and can be overridden
with environment variables, for example `ALM_TRAIN_LR=1e-4`.

## Limitations

- TinyStories is deliberately simple text, so perplexity here is not comparable
  with general-purpose language models.
- The held-out split is one file of the TinyStories training split. The tokenizer
  (not the model) was fitted on all files, including that one.
- CPU inference was measured on a desktop machine. It has not been benchmarked on
  a phone.
- No downstream benchmark (such as an lm-eval task) is included yet.

## License

[Apache 2.0](LICENSE)
