"""
web/server.py — local demo server for the ALM models.

A tiny FastAPI app that:
  - discovers the available models — the quantized GGUFs *and* the original
    full-precision PyTorch model,
  - loads them on demand (cached in-process),
  - serves a single-page chat UI (index.html),
  - streams generation token-by-token over Server-Sent Events (SSE), and
  - for every generated token, reports the chosen token's probability plus the
    top-k alternative tokens and their probabilities.

Two backends behind one streaming interface:
  - GGUF models  → llama-cpp-python with logits_all=True (logprobs per step).
  - fp32 original → our own `alm.model.ALM` loaded from best.pt, generated with
    a plain PyTorch loop so we read logits directly. This is the true original
    (pre-export, pre-quantization) and lets you compare how quantization shifts
    the probabilities — at the cost of speed (fp32, no KV cache).

Run:
    python -m uvicorn web.server:app --port 8000    # from the project root
    # then open http://localhost:8000
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

from llama_cpp import Llama

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
WEB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

app = FastAPI(title="ALM local demo")

# The original full-precision PyTorch model gets a synthetic id (it's not a file
# in models/ that llama.cpp would load).
TORCH_ID = "alm-original-fp32"

_MODELS: dict[str, Llama] = {}   # GGUF filename -> loaded Llama
_TORCH = {}                      # lazy singleton for the PyTorch model

_LABELS = {
    "alm-q4_k_m.gguf": "ALM 50M · 4-bit (Q4_K_M, 36 MB)",
    "alm-f16.gguf": "ALM 50M · f16 (101 MB)",
    TORCH_ID: "ALM 50M · fp32 original (PyTorch, slow)",
}


# ── PyTorch backend for the original model ───────────────────────────────────


class TorchLM:
    """The original ALM model (best.pt) with a manual, logit-exposing loop."""

    def __init__(self) -> None:
        import torch

        from alm.config import ModelConfig, TokenizerConfig
        from alm.model import ALM
        from alm.tokenizer import load_tokenizer

        self.torch = torch
        self.cfg = ModelConfig()
        self.tok = load_tokenizer(str(ROOT / TokenizerConfig().tokenizer_path))
        self.model = ALM(self.cfg)
        ckpt = torch.load(MODELS_DIR / "best.pt", map_location="cpu", weights_only=False)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()
        self.bos, self.eos = 0, 1

    def stream(self, prompt, max_tokens, temperature, top_p, n_probs):
        torch = self.torch
        F = torch.nn.functional
        ids = [self.bos] + self.tok.encode(prompt).ids
        x = torch.tensor([ids], dtype=torch.long)

        for _ in range(max_tokens):
            with torch.no_grad():
                logits = self.model(x)[0, -1]            # (vocab,)
            # Temperature-scaled distribution (used for BOTH display and sampling).
            probs = F.softmax(logits / max(temperature, 1e-5), dim=-1)

            tv, ti = probs.topk(n_probs)                 # top-k for display
            top = [{"tok": self.tok.decode([int(i)]), "p": float(p)}
                   for p, i in zip(tv, ti)]

            next_id = self._sample_top_p(probs, top_p)
            if next_id == self.eos:
                break
            yield {"token": self.tok.decode([next_id]),
                   "p": float(probs[next_id]), "top": top}

            x = torch.cat([x, torch.tensor([[next_id]])], dim=1)
            if x.shape[1] >= self.cfg.max_seq_len:
                break

    def _sample_top_p(self, probs, top_p: float) -> int:
        torch = self.torch
        sp, idx = torch.sort(probs, descending=True)
        # Keep the smallest set of tokens whose cumulative prob first reaches top_p.
        keep = (torch.cumsum(sp, 0) - sp) < top_p
        sp = sp * keep
        sp = sp / sp.sum()
        return int(idx[torch.multinomial(sp, 1)])


def get_torch() -> TorchLM:
    if "m" not in _TORCH:
        _TORCH["m"] = TorchLM()
    return _TORCH["m"]


# ── GGUF backend ─────────────────────────────────────────────────────────────


def get_llm(name: str) -> Llama:
    if name not in _MODELS:
        path = MODELS_DIR / name
        if not path.exists():
            raise FileNotFoundError(name)
        # logits_all=True is REQUIRED for per-token logprobs.
        _MODELS[name] = Llama(model_path=str(path), n_ctx=1024, n_threads=4,
                              logits_all=True, verbose=False)
    return _MODELS[name]


def gguf_stream(name, prompt, max_tokens, temperature, top_p, n_probs):
    llm = get_llm(name)
    stream = llm.create_completion(prompt, max_tokens=max_tokens,
                                   temperature=temperature, top_p=top_p,
                                   logprobs=n_probs, stream=True)
    for chunk in stream:
        ch = chunk["choices"][0]
        text = ch["text"]
        if not text:
            continue
        lp = ch.get("logprobs") or {}
        ev = {"token": text}
        tlp = (lp.get("token_logprobs") or [None])[0]
        if tlp is not None:
            ev["p"] = math.exp(tlp)
        tl = (lp.get("top_logprobs") or [None])[0]
        if tl:
            top = sorted(tl.items(), key=lambda kv: kv[1], reverse=True)
            ev["top"] = [{"tok": t, "p": math.exp(l)} for t, l in top[:n_probs]]
        yield ev


# ── Discovery ────────────────────────────────────────────────────────────────


def available_models() -> list[dict]:
    """4-bit and f16 GGUFs (smallest first), then the fp32 PyTorch original."""
    out = []
    for p in sorted(MODELS_DIR.glob("*.gguf"), key=lambda p: p.stat().st_size):
        out.append({"id": p.name, "label": _LABELS.get(p.name, p.name),
                    "size_mb": round(p.stat().st_size / 1e6, 1)})
    if (MODELS_DIR / "best.pt").exists():
        out.append({"id": TORCH_ID, "label": _LABELS[TORCH_ID], "size_mb": 200.0})
    return out


# ── API ──────────────────────────────────────────────────────────────────────


class GenReq(BaseModel):
    model: str
    prompt: str
    max_tokens: int = 120
    temperature: float = 0.7
    top_p: float = 0.9
    n_probs: int = 8


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (WEB_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/models")
def models():
    return {"models": available_models()}


@app.post("/api/load")
def load(req: GenReq):
    get_torch() if req.model == TORCH_ID else get_llm(req.model)
    return {"ok": True, "model": req.model}


@app.post("/api/generate")
def generate(req: GenReq) -> StreamingResponse:
    """Stream generation as SSE, dispatching to the right backend."""
    if req.model == TORCH_ID:
        source = get_torch().stream(req.prompt, req.max_tokens, req.temperature,
                                    req.top_p, req.n_probs)
    else:
        source = gguf_stream(req.model, req.prompt, req.max_tokens,
                             req.temperature, req.top_p, req.n_probs)

    def event_stream():
        n = 0
        for ev in source:
            n += 1
            yield f"data: {json.dumps(ev)}\n\n"
        yield f"data: {json.dumps({'done': True, 'n_tokens': n})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")
