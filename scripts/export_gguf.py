"""
scripts/export_gguf.py — HF model → GGUF (f16) → 4-bit quantized GGUF.

This wraps the two llama.cpp steps so the full train→deploy pipeline is scripted:

    best.pt ──convert_to_hf.py──▶ models/alm-hf ──(this script)──▶ 4-bit GGUF

Prerequisites (llama.cpp is an external tool, not a pip dependency):
  1. Clone llama.cpp:  git clone --depth 1 https://github.com/ggml-org/llama.cpp
  2. Get CPU binaries: either build it, or download a prebuilt release zip
     (llama-b*-bin-win-cpu-x64.zip) — provides llama-quantize / llama-cli /
     llama-perplexity.
  3. Register our tokenizer once: llama.cpp fingerprints BPE tokenizers against an
     allowlist. Our custom 32k byte-level BPE is a standard GPT-2-style ByteLevel
     tokenizer, so add its hash to conversion/base.py get_vocab_base_pre():

         if chkhsh == "107a9893c87f83f46c3e2090071099fdcafcc8efe04d9a05d147ca94a4177b56":
             res = "gpt-2"

     (Re-run once to print the hash if it ever changes; the script tells you.)

Usage:
    python scripts/export_gguf.py \
        --hf-dir models/alm-hf \
        --llama-cpp <path to cloned llama.cpp> \
        --llama-bin <path to llama.cpp binaries> \
        --quant Q4_K_M
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str], env: dict | None = None) -> None:
    print("»", " ".join(str(c) for c in cmd))
    subprocess.run(cmd, check=True, env=env)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-dir", default="models/alm-hf")
    ap.add_argument("--llama-cpp", required=True, help="Path to cloned llama.cpp repo")
    ap.add_argument("--llama-bin", required=True, help="Path to llama.cpp binaries dir")
    ap.add_argument("--out-f16", default="models/alm-f16.gguf")
    ap.add_argument("--out-quant", default="models/alm-q4_k_m.gguf")
    ap.add_argument("--quant", default="Q4_K_M")
    args = ap.parse_args()

    llama_cpp = Path(args.llama_cpp)
    convert = llama_cpp / "convert_hf_to_gguf.py"
    quantize = Path(args.llama_bin) / ("llama-quantize.exe" if os.name == "nt" else "llama-quantize")
    for p in (convert, quantize):
        if not p.exists():
            raise SystemExit(f"Not found: {p}")

    # Step 1: HF → f16 GGUF (weights + tokenizer). Point PYTHONPATH at the repo's
    # bundled gguf-py so the script's gguf version matches its expectations.
    env = dict(os.environ)
    env["PYTHONPATH"] = str(llama_cpp / "gguf-py")
    env.setdefault("PYTHONUTF8", "1")
    run([sys.executable, str(convert), args.hf_dir,
         "--outfile", args.out_f16, "--outtype", "f16"], env=env)

    # Step 2: f16 → 4-bit quantized GGUF.
    run([str(quantize), args.out_f16, args.out_quant, args.quant])

    for f in (args.out_f16, args.out_quant):
        mb = os.path.getsize(f) / 1e6
        print(f"  {f}: {mb:.1f} MB")
    print("Done. Run inference with:")
    print(f'  {Path(args.llama_bin) / "llama-cli"} -m {args.out_quant} -p "Once upon a time" -n 120')


if __name__ == "__main__":
    main()
