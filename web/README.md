# ALM local demo

A tiny local web app to chat with the from-scratch ALM models and *see the
model think*: it streams generation token-by-token and, for every step, shows
the chosen token's probability and the top-k alternatives the model considered.

![demo](demo.png)

## What it does

- **Model picker** — choose among three models: the 4-bit **Q4_K_M** GGUF, the
  **f16** GGUF, and the **fp32 original** — our actual `alm.model.ALM` loaded
  from `best.pt` (before any export/quantization). Great for comparing how
  quantization shifts the probabilities on the same prompt: the fp32 original is
  noticeably *more confident* than the 4-bit model. (The GGUFs run via
  llama-cpp-python; the fp32 original runs a plain PyTorch loop — correct but
  slower, ~28 tok/s on CPU, since it has no KV cache.)
- **Streaming chat** — tokens appear as they're generated (SSE).
- **Token probabilities** — each token is tinted by the model's confidence
  (green = confident, red/amber = uncertain). **Hover any token** to see the
  full top-k next-token distribution for that step in the side panel, with the
  chosen token highlighted.
- Everything runs on your **CPU** — no GPU, no cloud. The GGUFs use the exact
  quantized files we ship; the fp32 original uses the trained `best.pt`.

## Run

From the project root:

```bash
pip install fastapi "uvicorn[standard]" llama-cpp-python
#   (or: pip install -e ".[demo]")
python -m uvicorn web.server:app --port 8000
```

Then open <http://localhost:8000>.

Prerequisite: the GGUF models must exist in `../models` (produced by
`scripts/convert_to_hf.py` + `scripts/export_gguf.py`).

## How the probabilities work

`web/server.py` loads each model with `logits_all=True`, which lets
`llama-cpp-python` return per-step logprobs. The `/api/generate` endpoint streams
one SSE event per token:

```json
{"token": " there", "p": 0.224,
 "top": [{"tok": ",", "p": 0.770}, {"tok": " there", "p": 0.224}, ...]}
```

`p` is the sampled token's probability; `top` is the top-k candidates. The
frontend colors the token by `p` and renders `top` as bars on hover.

> Note: these are **base** language models trained on TinyStories — they
> *continue* text rather than follow chat instructions. Story-style prompts
> ("Once upon a time…") give the best results. Try `?sample=<prompt>` in the URL
> to auto-run one.
