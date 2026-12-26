#!/usr/bin/env python3
"""Auto-tune + compress a GGUF model to a target size/bpw.

Pipeline:
  1. Parse BF16 GGUF tensor inventory (manual header parse, no gguf-py dependency).
  2. Score per-tensor sensitivity: streaming RMS + outlier ratio from BF16 weights,
     optionally weighted by an imatrix file if present.
  3. Greedy allocation: start every tensor at its kind's minimum type, repeatedly
     upgrade the tensor with the best sensitivity-gain-per-byte until the size
     budget (target bpw or bytes) is met. Norms/gates/small tensors stay F32/BF16.
  4. Quantize via llama-quantize --tensor-type-file (+ --imatrix if given).
  5. Evaluate: llama-perplexity on a calibration sample + llama-bench at 2K.
  6. Optional feedback loop (--max-iters N --target-ppl X): if PPL exceeds target,
     upgrade the most sensitive tensors and requantize.

Model-generic GGUF compression tool: tensor classification covers MoE layouts
such as Inkling-2-Mini and Qwen4-35B-A3B (routed experts, shared experts,
attention/SSM/hyper-connection projections, PLE n-gram table, MTP layer).

Usage:
  python auto_compress.py --model model-bf16.gguf --target-bpw 2.6 \
      --llama-dir ./llama --imatrix imatrix.gguf --calibration calibration.txt \
      --out model-compressed.gguf [--dry-run] [--max-iters 2 --target-ppl 7.5] [--vision]

Presets / weight modifications:
  --quality-4bit      strict >=4-bit floor (Q4_K / IQ4_NL min)
  --nemochonk         NemoChonk (Mistral 5 Nano) quality preset: F32 SSM/router/
                      hyper-connections, Q6_K embeddings, and --safeguards
  --alloc-search      estimate per-tensor quantization error and minimize it
                      under the size budget (greedy plus exchanges); weight by
                      imatrix activation RMS with --imatrix-sensitivity
  --asymmetric        asymmetric MoE: attn Q8_0/Q6_K, shexp Q8_0, down Q3_K/IQ3_S/IQ4_NL,
                      gate/up Q2_K/IQ2_S/IQ3_XXS, MTP blk.40 Q4_K
  --decouple-ngram    split per_layer_token_embd.weight into -00002-of-00002.gguf
                      (launch with --lazy-mode off; --ple <shard2> also works)
  --mtp-draft         print llama-server speculative decoding flags
                      (--spec-type draft-mtp --spec-draft-n-max N; default 3)
"""

from __future__ import annotations
import argparse
import json
import math
import os
import re
import subprocess
import sys
import threading
import time

import pathlib as _hv_path
import sys as _hv_sys

_hv_root = next(
    p
    for p in _hv_path.Path(__file__).resolve().parents
    if (p / "tools" / "HosoVerify" / "checks" / "python").is_dir()
)
_hv_sys.path.insert(0, str(_hv_root / "tools" / "HosoVerify" / "checks" / "python"))
HERE = os.path.dirname(os.path.abspath(__file__))
HOSOHOSO_ROOT = os.path.dirname(HERE)
if HOSOHOSO_ROOT not in sys.path:
    sys.path.insert(0, HOSOHOSO_ROOT)
from HosoCompress.alloc_search import allocate_search, build_costs
from HosoHelper.gguf_io import (
    load_imatrix_activations,
    parse_gguf,
    read_tensor_sample,
    tensor_bytes,
)
from HosoHelper.llama import llama_tool

# quantization ladders per tensor kind, low -> high bpw (NVFP4 excluded: llama-quantize cannot produce it from BF16)
LADDERS = {
    "expert_gate_up": ["IQ1_M", "IQ2_XXS", "IQ2_S", "IQ3_XXS", "Q2_0", "MXFP4", "Q4_K"],
    "expert_down": ["Q2_0", "IQ2_XXS", "IQ3_XXS", "MXFP4", "Q4_K", "Q6_K"],
    "shexp": ["Q4_K", "Q6_K", "Q8_0"],
    "mtp": ["Q4_K"],
    "attn": ["Q4_K", "Q5_K", "Q6_K", "Q8_0"],
    "embed": ["IQ4_XS", "Q8_0"],
    "ple": ["IQ4_NL"],
    "vision": ["Q4_K", "Q6_K", "Q8_0"],
    "small": ["F32"],  # norms, gates, biases, convs: never quantize
    "bf16_keep": ["BF16"],  # sink/conv projections kept BF16 (matches Ora map)
}
# Speed preset: Native-style fast expert types. Single-rung expert/attn
# ladders = fixed types; minimums total 2.639bpw allocated at --target-bpw 2.6
# (budget only gates upgrades).
# Requires --imatrix (IQ1_S/IQ2_XS quantizers assert without imatrix data;
# attn/expert tensors have entries; embed IQ4_XS needs none).
# Measured on Inkling-2-Mini (2026-12-15): PPL 8.4072 +/- 0.133 (vs Auto
# 8.7271), 2.643bpw actual, pp/tg 2411/97.6 @2K r3 (tg ~4% below Auto r3 log).
# IQ1_S attn was tested and rejected (PPL 13.13, tg +8% @2K).
# Measured on Qwen4-35B-A3B: speed preset PPL 10.5847 at 3.3533 bpw; the 4-bit
# floor preset (--quality-4bit) measured PPL 6.80 on the same model.
SPEED_LADDERS = {
    "expert_gate_up": ["IQ1_S"],
    "expert_down": ["IQ4_NL"],
    "shexp": ["Q8_0"],
    "mtp": ["Q4_K"],
    "attn": ["IQ2_XS"],
    "embed": ["IQ4_XS", "Q8_0"],
    "ple": ["IQ4_NL"],
    "vision": ["IQ4_NL", "Q8_0"],
    "small": ["F32"],
    "bf16_keep": ["BF16"],
}
# 4-bit High-Quality preset (minimal quality loss; strict >=4-bit floor on all weights)
FOURBIT_LADDERS = {
    "expert_gate_up": ["Q4_K", "Q5_K", "Q6_K"],
    "expert_down": ["Q4_K", "Q6_K"],
    "shexp": ["Q4_K", "Q6_K", "Q8_0"],
    "mtp": ["Q4_K"],
    "attn": ["Q4_K", "Q5_K", "Q6_K", "Q8_0"],
    "embed": ["Q4_K", "Q8_0"],
    "ple": ["IQ4_NL"],
    "vision": ["Q4_K", "Q6_K", "Q8_0"],
    "small": ["F32"],
    "bf16_keep": ["BF16"],
}
# Asymmetric MoE preset (targets ~14.5 GB model weights inside 16 GB VRAM):
#   - attention projections at Q8_0 / Q6_K
#   - shared experts at Q8_0
#   - ffn_down_exps at Q3_K / IQ3_S / IQ4_NL (higher precision: residual write-back)
#   - ffn_gate_exps / ffn_up_exps at Q2_K / IQ2_S / IQ3_XXS (feature filter)
#   - MTP layer blk.40 at Q4_K, PLE n-gram table at IQ4_NL (decoupled via --decouple-ngram)
ASYMMETRIC_LADDERS = {
    "expert_gate_up": ["Q2_K", "IQ2_S", "IQ3_XXS"],
    "expert_down": ["Q3_K", "IQ3_S", "IQ4_NL"],
    "shexp": ["Q8_0"],
    "mtp": ["Q4_K"],
    "attn": ["Q6_K", "Q8_0"],
    "embed": ["Q4_K", "Q8_0"],
    "ple": ["IQ4_NL"],
    "vision": ["Q6_K", "Q8_0"],
    "small": ["F32"],
    "bf16_keep": ["BF16"],
}
KEEP_F32_RE = re.compile(
    r"(norm|_inp\.|gate_inp|exp_probs|_bias|clip|conv\.weight|res_query|ctrl_|sink.*bias|_scale$)"
)
KEEP_BF16_RE = re.compile(r"(sink_proj|conv_proj)")

# NemoChonk (Mistral 5 Nano): 95B-A7B hybrid Gated DeltaNet + sparse attention MoE.
# Quality-focused preset inspired by precision-preserving post-training: keep SSM
# state/gates, hyper-connections, routers and norms in F32; Q6_K embeddings; and
# leave the sparse indexer / shared-expert latent projections in the attention ladder.
NEMOCHONK_LADDERS = {
    "expert_gate_up": ["IQ2_XXS", "IQ2_S", "Q2_K", "IQ3_XXS", "Q4_K"],
    "expert_down": ["IQ2_XXS", "Q2_K", "IQ3_XXS", "Q4_K", "Q6_K"],
    "shexp": ["Q4_K", "Q6_K", "Q8_0"],
    "mtp": ["Q4_K"],
    "attn": ["Q4_K", "Q5_K", "Q6_K", "Q8_0"],
    "embed": ["Q6_K", "Q8_0"],
    "ple": ["IQ4_NL"],
    "vision": ["Q4_K", "Q6_K", "Q8_0"],
    "small": ["F32"],
    "bf16_keep": ["BF16"],
}
_SSM_SMALL = (
    ".ssm_a.",
    ".ssm_alpha.",
    ".ssm_beta.",
    ".ssm_conv1d.",
    ".ssm_dt.",
    ".ssm_norm.",
)
_HC_SMALL = ("_mix", "_read", "_write")


def kind_of(name: str) -> str:
    if "per_layer_token_embd" in name:
        return "ple"
    if "token_embd.weight" in name or name == "output.weight":
        return "embed"
    if KEEP_BF16_RE.search(name):
        return "bf16_keep"
    if name.startswith("mmproj.") or name.startswith("vis."):
        return "vision"
    if KEEP_F32_RE.search(name) or "ffn_gate_inp" in name:
        return "small"
    # NemoChonk tiny SSM state/gate tensors and hyper-connections: never quantize.
    if any(s in name for s in _SSM_SMALL):
        return "small"
    if (".hc_" in name and any(s in name for s in _HC_SMALL)) or (
        name.startswith("hc_") and any(s in name for s in _HC_SMALL)
    ):
        return "small"
    if name.startswith("blk.40.") or ".nextn." in name:
        return "mtp"
    if "shexp" in name or "ffn_latent_" in name:
        return "shexp"
    if "ffn_gate_up_exps" in name or "ffn_gate_exps" in name or "ffn_up_exps" in name:
        return "expert_gate_up"
    if "ffn_down_exps" in name:
        return "expert_down"
    if (
        "attn_" in name
        or "ssm_out" in name
        or "indexer." in name
        or "ffn_up.weight" in name
        or "ffn_down.weight" in name
    ) and name.endswith(".weight"):
        return "attn"
    if any(
        s in name
        for s in (
            "hc_attn_up",
            "hc_ffn_up",
            "hc_attn_down_inject",
            "hc_ffn_down_inject",
            "output_hc_up",
            "output_hc_down",
            "hc_head_up",
            "hc_head_down",
        )
    ) and name.endswith(".weight"):
        return "attn"
    return "small"


def is_nemochonk(tensors) -> bool:
    names = {t["name"] for t in tensors}
    return any(n.endswith(".ssm_a.weight") for n in names) and any(
        n.endswith(".ffn_up_exps.weight") for n in names
    )


def apply_safeguards(tensors, choice, budget=None, ladders=None, scores=None):
    """Precision guardrails for sensitive tensors; returns set of safeguarded names."""
    layers = [
        int(m.group(1))
        for t in tensors
        if (m := re.search(r"blk\.(\d+)\.", t["name"])) and kind_of(t["name"]) != "mtp"
    ]
    edge = {min(layers), max(layers)} if layers else set()
    safeguarded = set()
    for t in tensors:
        name = t["name"]
        if "ffn_gate_inp" in name:
            choice[name] = "F32"
            safeguarded.add(name)
        elif name == "token_embd.weight":
            choice[name] = "BF16"
            safeguarded.add(name)
        elif name == "output.weight":
            choice[name] = "Q6_K"
            safeguarded.add(name)
        else:
            m = re.search(r"blk\.(\d+)\.", name)
            if (
                m
                and int(m.group(1)) in edge
                and kind_of(name) in ("attn", "expert_gate_up", "expert_down", "shexp")
            ):
                choice[name] = "Q8_0"
                safeguarded.add(name)
    # NemoChonk-specific precision guards: SSM state/gates, hyper-connections,
    # shared-expert latent projections and sparse indexer projections.
    for t in tensors:
        name = t["name"]
        if any(s in name for s in _SSM_SMALL):
            choice[name] = "F32"
            safeguarded.add(name)
        elif (".hc_" in name or name.startswith("hc_")) and any(
            s in name for s in _HC_SMALL
        ):
            choice[name] = "F32"
            safeguarded.add(name)
        elif "ffn_latent_" in name:
            choice[name] = "Q8_0"
            safeguarded.add(name)
        elif "indexer." in name and name.endswith(".weight") and "norm" not in name:
            choice[name] = "Q8_0"
            safeguarded.add(name)
    if budget is not None and ladders is not None:
        total = sum(tensor_bytes(t["dims"], choice[t["name"]]) for t in tensors)
        while total > budget:
            best_cand = None
            for t in tensors:
                name = t["name"]
                if name in safeguarded:
                    continue
                lad = ladders[kind_of(name)]
                cur = choice[name]
                if cur not in lad:
                    continue
                idx = lad.index(cur)
                if idx == 0:
                    continue
                nxt = lad[idx - 1]
                freed = tensor_bytes(t["dims"], cur) - tensor_bytes(t["dims"], nxt)
                if freed <= 0:
                    continue
                sc = (scores or {}).get(name, 1.0) / freed
                if best_cand is None or sc < best_cand[0]:
                    best_cand = (sc, name, nxt, freed)
            if best_cand is None:
                break
            _, name, nxt, freed = best_cand
            choice[name] = nxt
            total -= freed
    return safeguarded


def compute_bpw_accounting(tensors, choice, ple_rows_accessed_per_tok=16):
    """Compute honest total, non-PLE, and PLE BPW accounting from tensor allocation."""
    total_bytes = 0
    total_params = 0
    ple_bytes = 0
    ple_params = 0
    for t in tensors:
        nb = tensor_bytes(t["dims"], choice[t["name"]])
        np_ = math.prod(t["dims"])
        total_bytes += nb
        total_params += np_
        if kind_of(t["name"]) == "ple":
            ple_bytes += nb
            ple_params += np_
    non_ple_bytes = total_bytes - ple_bytes
    non_ple_params = total_params - ple_params
    ple_total_bpw = (ple_bytes * 8.0 / ple_params) if ple_params > 0 else 0.0
    return {
        "total_bytes": total_bytes,
        "total_params": total_params,
        "total_bpw": (total_bytes * 8.0 / total_params) if total_params > 0 else 0.0,
        "ple_params": ple_params,
        "ple_bytes": ple_bytes,
        "ple_total_bpw": ple_total_bpw,
        "non_ple_bpw": (non_ple_bytes * 8.0 / non_ple_params)
        if non_ple_params > 0
        else 0.0,
        "accessed_ple_bpw": ple_total_bpw,
        "ple_rows_accessed_per_tok": ple_rows_accessed_per_tok if ple_params > 0 else 0,
    }


def sensitivity_scores(path, tensors, data_start, sample_bytes=1 << 22, act_rms=None):
    """Per-tensor sensitivity proxy: RMS * (1 + outlier_ratio), streamed from BF16 data.
    Only F32/F16/BF16 tensors are scored; others get a neutral score."""
    import numpy as np

    scores = {}
    with open(path, "rb") as f:
        for t in tensors:
            if t["type_id"] not in (0, 1, 30):
                scores[t["name"]] = 1.0
                continue
            a = read_tensor_sample(f, t, data_start, sample_bytes)
            if a is None or a.size == 0:
                scores[t["name"]] = 1.0
                continue
            rms = float(np.sqrt(np.mean(a.astype(np.float64) ** 2)))
            mean_abs = float(np.mean(np.abs(a))) or 1e-12
            outlier = float(np.max(np.abs(a))) / mean_abs
            scores[t["name"]] = rms * (1.0 + math.log1p(outlier))
    if act_rms:
        vals = [act_rms[t["name"]] for t in tensors if t["name"] in act_rms]
        if vals:
            mean_act = sum(vals) / len(vals)
            if mean_act > 0:
                for t in tensors:
                    if t["name"] in act_rms:
                        scores[t["name"]] = (
                            scores.get(t["name"], 1.0) * act_rms[t["name"]] / mean_act
                        )
    return scores


def allocate(tensors, scores, budget_bytes, ladders=None):
    """Greedy: start at ladder minimum, upgrade best sensitivity-gain/byte until budget."""
    choice, level = {}, {}
    total = 0
    for t in tensors:
        lad = (ladders or LADDERS)[kind_of(t["name"])]
        choice[t["name"]] = lad[0]
        level[t["name"]] = 0
        total += tensor_bytes(t["dims"], lad[0])
    # gain of upgrading one level ~ sensitivity * relative bpw reduction of error (heuristic: 2x per level)
    while True:
        best, best_ratio = None, 0.0
        for t in tensors:
            lad = (ladders or LADDERS)[kind_of(t["name"])]
            lv = level[t["name"]]
            if lv + 1 >= len(lad):
                continue
            cur = tensor_bytes(t["dims"], lad[lv])
            nxt = tensor_bytes(t["dims"], lad[lv + 1])
            gain = scores.get(t["name"], 1.0) * (cur / max(nxt, 1))
            ratio = gain / max(nxt - cur, 1)
            if (
                nxt - cur > 0
                and total + (nxt - cur) <= budget_bytes
                and ratio > best_ratio
            ):
                best, best_ratio = (t, nxt - cur), ratio
        if best is None:
            break
        t, delta = best
        level[t["name"]] += 1
        choice[t["name"]] = (ladders or LADDERS)[kind_of(t["name"])][level[t["name"]]]
        total += delta
    return choice, total


def run(cmd, log):
    """Run a subprocess, mirroring its output live and appending it to log."""
    print("+", " ".join(cmd), flush=True)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    t0 = time.time()
    log.write(f"$ {' '.join(cmd)}\n")
    log.flush()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    out_lines: list[str] = []
    err_lines: list[str] = []

    def pump(stream, mirror, lines):
        for line in iter(stream.readline, ""):
            lines.append(line)
            mirror.write(line)
            mirror.flush()
            log.write(line)
            log.flush()
        stream.close()

    threads = [
        threading.Thread(
            target=pump, args=(proc.stdout, sys.stdout, out_lines), daemon=True
        ),
        threading.Thread(
            target=pump, args=(proc.stderr, sys.stderr, err_lines), daemon=True
        ),
    ]
    for t in threads:
        t.start()
    rc = proc.wait()
    for t in threads:
        t.join()
    log.write(f"rc={rc} {time.time() - t0:.1f}s\n")
    log.flush()
    if rc != 0:
        tail = "".join(err_lines[-20:]).strip() or "".join(out_lines[-20:]).strip()
        detail = f"\n{tail}" if tail else ""
        raise RuntimeError(
            f"command failed with exit code {rc}: {' '.join(cmd)}{detail}"
        )
    return "".join(out_lines)


def _file_stamp(path):
    """Identity of a file for cache sidecars: absolute path, size, and mtime."""
    info = {"path": os.path.abspath(path)}
    try:
        st = os.stat(path)
    except OSError:
        return info
    info["size"] = st.st_size
    info["mtime_ns"] = st.st_mtime_ns
    return info


def _load_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="BF16/F32 GGUF source")
    ap.add_argument("--out", required=True)
    ap.add_argument("--target-bpw", type=float, default=2.6)
    ap.add_argument("--target-size", default=None, help="e.g. 8.45GB (overrides bpw)")
    ap.add_argument("--llama-dir", default="./llama")
    ap.add_argument("--imatrix", default=None)
    ap.add_argument(
        "--imatrix-chunks",
        type=int,
        default=8,
        help="chunks for automatic llama-imatrix fallback when no --imatrix is given (default 8)",
    )
    ap.add_argument(
        "--routing-stats",
        default=None,
        help="path to routing stats .npz for expert weighting",
    )
    ap.add_argument(
        "--ple-quant",
        choices=["IQ4_NL", "Q8_0"],
        default="IQ4_NL",
        help="PLE n-gram table quantization type",
    )
    ap.add_argument("--calibration", default=None, help="text file for perplexity eval")
    ap.add_argument("--target-ppl", type=float, default=None)
    ap.add_argument("--max-iters", type=int, default=1)
    ap.add_argument(
        "--dry-run", action="store_true", help="allocation only, no quantize/eval"
    )
    ap.add_argument(
        "--no-sensitivity",
        action="store_true",
        help="skip BF16 weight scan (kind heuristic only)",
    )
    ap.add_argument(
        "--imatrix-sensitivity",
        action="store_true",
        help="weight sensitivity scores by imatrix activation RMS (requires --imatrix)",
    )
    ap.add_argument(
        "--alloc-search",
        action="store_true",
        help="Ora-style mixed-precision search: estimate each tensor's quantization error from weights (+ imatrix activation RMS) and minimize total error under the size budget",
    )
    ap.add_argument(
        "--speed",
        action="store_true",
        help="speed compression preset: aggressive quant ladder (IQ1_S/IQ2_XS) targeting highest tok/s (requires --imatrix; ~2.72bpw at target 2.6)",
    )
    ap.add_argument(
        "--quality-4bit",
        action="store_true",
        help="quality-first compression preset: strict >=4-bit floor across all layers (Q4_K/IQ4_NL minimum) for maximal accuracy",
    )
    ap.add_argument(
        "--asymmetric",
        action="store_true",
        help="asymmetric MoE compression preset: preserves attention and shared experts at higher bit-depths while compacting routed experts",
    )
    ap.add_argument(
        "--nemochonk",
        action="store_true",
        help="NemoChonk preset: precision-guarded SSM/hyper-connection/router tensors, Q6_K embeddings, and --safeguards",
    )
    ap.add_argument(
        "--decouple-ngram",
        action="store_true",
        help="split per_layer_token_embd.weight (PLE n-gram table) into a separate GGUF shard",
    )
    ap.add_argument(
        "--mtp-draft",
        action="store_true",
        help="ensure blk.40 MTP layer is quantized to Q4_K and print speculative-decoding launch flags",
    )
    ap.add_argument(
        "--mtp-draft-max",
        type=int,
        default=3,
        help="max draft tokens for --spec-draft-n-max (default 3)",
    )
    ap.add_argument(
        "--bench-flash-attn",
        default=None,
        choices=["on", "off", "auto"],
        help="pass -fa to the eval llama-bench only",
    )
    ap.add_argument(
        "--bench-kv-quant",
        default=None,
        help="pass -ctk/-ctv to the eval llama-bench only (e.g. q8_0; measured tg +6.8pct @64K, noise @2K/16K)",
    )
    ap.add_argument(
        "--skip-bench",
        action="store_true",
        help="skip llama-bench after quantization (useful for very large models or VRAM-limited hosts)",
    )
    ap.add_argument(
        "--safeguards",
        action="store_true",
        help="enable precision safeguards for critical layers",
    )
    ap.add_argument(
        "--awq",
        action="store_true",
        help="run awq_scale.py to patch model weights before quantization",
    )
    ap.add_argument(
        "--awq-alpha", type=float, default=0.25, help="AWQ scale alpha (default 0.25)"
    )
    ap.add_argument(
        "--gptq-stats",
        default=None,
        help="path to STATS.npz for GPTQ error-feedback pre-quantization patching",
    )
    ap.add_argument(
        "--abliterate-direction",
        default=None,
        help="path to refusal direction .npy/.npz; run abliterate.py before quantization",
    )
    ap.add_argument(
        "--abliterate-layer",
        type=int,
        default=16,
        help="residual layer for the refusal direction (default 16)",
    )
    ap.add_argument(
        "--abliterate-strength",
        type=float,
        default=1.5,
        help="abliteration strength multiplier (default 1.5)",
    )
    ap.add_argument(
        "--abliterate-out",
        default=None,
        help="abliterated GGUF path (default: <out stem>.abliterated.gguf)",
    )
    ap.add_argument(
        "--vision",
        action="store_true",
        help="quantize the vision tower (mmproj.* / vis.*) and print the llama-server launch flag",
    )
    ap.add_argument(
        "--target-bpw-range",
        default=None,
        help="optional MIN,MAX total bpw guardrail (e.g. 3.5,4.5); warns if allocation lands outside",
    )
    ap.add_argument(
        "--allow-bpw-outside-range",
        action="store_true",
        help="suppress --target-bpw-range warnings/errors",
    )
    args = ap.parse_args()
    if args.alloc_search and args.no_sensitivity:
        ap.error("--alloc-search cannot be combined with --no-sensitivity")

    model_path = args.model
    if not os.path.exists(model_path) and (
        "/" in model_path or model_path.startswith("http")
    ):
        resolve_script = os.path.join(HOSOHOSO_ROOT, "HosoHelper", "resolve_hf.py")
        if os.path.exists(resolve_script):
            import subprocess

            print(f"Resolving model from Hugging Face: {model_path}...", flush=True)
            res = subprocess.run(
                [sys.executable, resolve_script, model_path, "models"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if res.stdout:
                print(res.stdout, end="", flush=True)
            if res.stderr:
                print(res.stderr, end="", file=sys.stderr, flush=True)
            if res.returncode == 0:
                for line in res.stdout.splitlines():
                    if line.startswith("RESOLVED_MODEL_PATH="):
                        model_path = line.split("=", 1)[1].strip()
                        break
            else:
                raise RuntimeError(
                    f"Failed to resolve Hugging Face model: {res.stderr or res.stdout}"
                )
        if args.out and not os.path.isabs(args.out):
            pass
    if args.abliterate_direction:
        abl_out = args.abliterate_out
        if not abl_out:
            stem = args.out[:-5] if args.out.lower().endswith(".gguf") else args.out
            abl_out = stem + ".abliterated.gguf"
        abl_params_path = abl_out + ".params.json"
        abl_params = {
            "direction": _file_stamp(args.abliterate_direction),
            "layer": args.abliterate_layer,
            "strength": args.abliterate_strength,
            "source": _file_stamp(model_path),
        }
        if args.dry_run:
            print(f"dry-run: skipping abliteration (would write {abl_out})")
        elif os.path.exists(abl_out) and _load_json(abl_params_path) == abl_params:
            print(f"reusing existing abliterated model: {abl_out}", flush=True)
            model_path = abl_out
        else:
            abl_cmd = [
                sys.executable,
                os.path.join(HOSOHOSO_ROOT, "abliteration", "abliterate.py"),
                "--model",
                model_path,
                "--out",
                abl_out,
                "--direction",
                args.abliterate_direction,
                "--layer",
                str(args.abliterate_layer),
                "--strength",
                str(args.abliterate_strength),
                "--force",
            ]
            print("+", " ".join(abl_cmd), flush=True)
            r = subprocess.run(
                abl_cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if r.stdout:
                print(r.stdout, end="", flush=True)
            if r.stderr:
                print(r.stderr, end="", file=sys.stderr, flush=True)
            if r.returncode != 0:
                raise RuntimeError(
                    f"abliteration failed (rc={r.returncode}): {' '.join(abl_cmd)}"
                )
            with open(abl_params_path, "w", encoding="utf-8") as f:
                json.dump(abl_params, f, indent=2, sort_keys=True)
            model_path = abl_out

    tensors, data_start = parse_gguf(model_path)
    n_params = sum(math.prod(t["dims"]) for t in tensors)
    detected_nemochonk = is_nemochonk(tensors)
    if args.nemochonk:
        args.safeguards = True
    if args.nemochonk:
        ladders = dict(NEMOCHONK_LADDERS)
    elif args.asymmetric:
        ladders = dict(ASYMMETRIC_LADDERS)
    elif args.quality_4bit:
        ladders = dict(FOURBIT_LADDERS)
    elif args.speed:
        ladders = dict(SPEED_LADDERS)
    elif detected_nemochonk:
        ladders = dict(NEMOCHONK_LADDERS)
    else:
        ladders = dict(LADDERS)
    if args.ple_quant == "Q8_0":
        ladders["ple"] = [
            "Q8_0"
        ]  # higher-fidelity PLE n-gram table (~21.76 GB vs 11.5 GB IQ4_NL)
    if args.decouple_ngram:
        ple_params = sum(
            math.prod(t["dims"]) for t in tensors if kind_of(t["name"]) == "ple"
        )
        budget_params = n_params - ple_params
        ple_min_bytes = sum(
            tensor_bytes(t["dims"], ladders["ple"][0])
            for t in tensors
            if kind_of(t["name"]) == "ple"
        )
    else:
        budget_params = n_params
        ple_min_bytes = 0
    vision_params = sum(
        math.prod(t["dims"]) for t in tensors if kind_of(t["name"]) == "vision"
    )
    vision_min_bytes = sum(
        tensor_bytes(t["dims"], ladders["vision"][0])
        for t in tensors
        if kind_of(t["name"]) == "vision"
    )
    if args.vision:
        budget_params += vision_params
        vision_min_bytes = 0
    if args.target_size:
        s = args.target_size.lower().rstrip("b")
        mult = {
            "k": 1e3,
            "m": 1e6,
            "g": 1e9,
            "t": 1e12,
            "kib": 1024,
            "mib": 1024**2,
            "gib": 1024**3,
        }
        budget = int(
            float(s.rstrip("kmgtib"))
            * mult.get(s[-3:] if s.endswith("ib") else s[-1], 1)
        )
    else:
        budget = (
            int(budget_params * args.target_bpw / 8) + ple_min_bytes + vision_min_bytes
        )
    print(
        f"tensors={len(tensors)} params={n_params / 1e9:.2f}B budget={budget / 1e9:.2f}GB ({budget * 8 / max(budget_params, 1):.2f} bpw over {budget_params / 1e9:.2f}B weights)"
        + (f" (incl. {vision_params / 1e9:.2f}B vision)" if args.vision else "")
    )

    act_rms = (
        load_imatrix_activations(args.imatrix)
        if (args.imatrix_sensitivity and args.imatrix)
        else None
    )
    import numpy as np

    routing_stats = np.load(args.routing_stats) if args.routing_stats else None
    costs = (
        build_costs(model_path, tensors, data_start, ladders, kind_of, act_rms=act_rms)
        if args.alloc_search
        else None
    )
    scores = (
        {t["name"]: 1.0 for t in tensors}
        if (args.no_sensitivity or args.alloc_search)
        else sensitivity_scores(model_path, tensors, data_start, act_rms=act_rms)
    )
    if routing_stats is not None:
        # Routing-guided weighting: scale expert-tensor sensitivity by per-layer
        # mean expert routing counts (n_l), log-compressed and normalized to
        # mean 1 so high-activity layers win precision under the global budget.
        layer_w = {}
        for t in tensors:
            name = t["name"]
            if kind_of(name) not in ("expert_gate_up", "expert_down"):
                continue
            m = re.search(r"blk\.(\d+)\.", name)
            if not m:
                continue
            key = f"n_{int(m.group(1))}"
            if key in routing_stats:
                layer_w[int(m.group(1))] = float(np.log1p(np.mean(routing_stats[key])))
        if layer_w:
            wmean = sum(layer_w.values()) / len(layer_w)
            for t in tensors:
                name = t["name"]
                m = re.search(r"blk\.(\d+)\.", name)
                if (
                    m
                    and kind_of(name) in ("expert_gate_up", "expert_down")
                    and int(m.group(1)) in layer_w
                ):
                    weight = layer_w[int(m.group(1))] / wmean
                    if costs is not None:
                        costs[name] = [
                            (ty, nbytes, error * weight)
                            for ty, nbytes, error in costs[name]
                        ]
                    else:
                        scores[name] = scores.get(name, 1.0) * weight
    if args.speed and not args.imatrix:
        print(
            "WARNING: --speed types IQ1_S/IQ2_XS require --imatrix (quantizer asserts without imatrix data)"
        )
    if costs is not None:
        choice, total, objective = allocate_search(tensors, costs, budget)
        print(f"alloc-search: predicted weighted error={objective:.6g}")
    else:
        choice, total = allocate(tensors, scores, budget, ladders)

    safeguarded = set()
    if args.safeguards:
        # Precision guardrails (override budget-driven allocation):
        # router (ffn_gate_inp) F32, token_embd.weight BF16, output.weight Q6_K,
        # first/last block projections Q8_0 (norms/gates/MTP untouched).
        # NemoChonk adds F32 SSM state/gates and hyper-connections, Q8_0 latent
        # projections and sparse indexer projections.
        # Rebalance non-safeguarded tensors downward if guardrails exceed budget.
        safeguarded = apply_safeguards(
            tensors, choice, budget=budget, ladders=ladders, scores=scores
        )
        total = sum(tensor_bytes(t["dims"], choice[t["name"]]) for t in tensors)
        if total > budget:
            over = total - budget
            print(
                f"WARNING: safeguards raise allocation to {total / 1e9:.2f}GB > budget {budget / 1e9:.2f}GB (+{over / 1e9:.2f}GB even after downgrading non-safeguarded tensors)"
            )
    needs_imatrix = {"IQ1_S", "IQ1_M", "IQ2_XS", "IQ2_XXS", "IQ2_S", "IQ3_XXS"}
    fallback_kind = None
    if not args.imatrix and any(choice[t["name"]] in needs_imatrix for t in tensors):
        imatrix_exe = (
            llama_tool(args.llama_dir, "llama-imatrix") if args.llama_dir else ""
        )
        imatrix_error = None
        if args.calibration and imatrix_exe and os.path.exists(imatrix_exe):
            imatrix_path = args.out + ".imatrix.gguf"
            imatrix_cmd = [
                imatrix_exe,
                "-m",
                model_path,
                "-f",
                args.calibration,
                "-o",
                imatrix_path,
                "--chunks",
                str(args.imatrix_chunks),
                "-c",
                "512",
            ]
            print(
                "no imatrix: generating fallback imatrix: " + " ".join(imatrix_cmd),
                flush=True,
            )
            r = subprocess.run(
                imatrix_cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if r.returncode == 0 and os.path.exists(imatrix_path):
                args.imatrix = imatrix_path
                print(f"no imatrix: using generated imatrix {imatrix_path}", flush=True)
            else:
                tail = (r.stderr or r.stdout or "").strip().splitlines()
                imatrix_error = f"llama-imatrix exited with rc={r.returncode}" + (
                    f": {tail[-1]}" if tail else ""
                )
        else:
            imatrix_error = "pass --imatrix or --calibration with --llama-dir for automatic imatrix fallback"
        if imatrix_error is not None:
            if args.speed:
                raise RuntimeError(
                    f"--speed requires an imatrix; automatic imatrix generation failed: {imatrix_error}"
                )
            print(f"no imatrix: {imatrix_error}; using non-IQ fallback", flush=True)
            fallback_kind = "non_iq"
    if args.imatrix:
        itensors, _ = parse_gguf(args.imatrix)
        have = {
            t["name"][: -len(".in_sum2")]
            for t in itensors
            if t["name"].endswith(".in_sum2")
        }
        fallback = {
            "attn": "Q4_K",
            "expert_gate_up": "Q4_K",
            "expert_down": "Q4_K",
            "shexp": "Q8_0",
            "mtp": "Q4_K",
            "embed": "IQ4_XS",
            "ple": "IQ4_NL",
            "vision": "Q4_K",
        }
        n_fb = 0
        for t in tensors:
            name = t["name"]
            if name in have:
                continue
            if choice[name] in needs_imatrix or (
                name.endswith("_exps.weight") and choice[name].startswith("IQ")
            ):
                repl = fallback[kind_of(name)]
                if choice[name] != repl:
                    choice[name] = repl
                    n_fb += 1
        if n_fb:
            total = sum(tensor_bytes(t["dims"], choice[t["name"]]) for t in tensors)
            fallback_kind = "non_iq"
            print(f"imatrix fallback: {n_fb} tensors missing from imatrix -> Q4_K")
    else:
        # IQ2/IQ3 need an importance matrix; without one, step up to the
        # nearest non-IQ type in the same ladder (e.g. IQ2_XXS -> Q2_K).
        n_fb = 0
        for t in tensors:
            cur = choice[t["name"]]
            if cur not in needs_imatrix:
                continue
            lad = ladders[kind_of(t["name"])]
            idx = lad.index(cur) if cur in lad else len(lad)
            repl = next((x for x in lad[idx + 1 :] if x not in needs_imatrix), None)
            if repl is None:
                repl = next(
                    (x for x in reversed(lad[:idx]) if x not in needs_imatrix), "Q4_K"
                )
            choice[t["name"]] = repl
            n_fb += 1
        if n_fb:
            total = sum(tensor_bytes(t["dims"], choice[t["name"]]) for t in tensors)
            fallback_kind = "non_iq"
            print(
                f"no imatrix: {n_fb} IQ tensors stepped up to non-IQ types (pass --imatrix for IQ2/IQ3)"
            )
    acct = compute_bpw_accounting(tensors, choice)
    print(
        f"allocated size={total / 1e9:.2f}GB (total={acct['total_bpw']:.3f} bpw, "
        f"non_ple={acct['non_ple_bpw']:.3f} bpw, ple_total={acct['ple_total_bpw']:.3f} bpw, "
        f"accessed_ple={acct['accessed_ple_bpw']:.3f} bpw)"
    )
    if args.target_bpw_range and not args.allow_bpw_outside_range:
        try:
            lo_s, hi_s = args.target_bpw_range.split(",", 1)
            lo, hi = float(lo_s), float(hi_s)
            if acct["total_bpw"] < lo or acct["total_bpw"] > hi:
                print(
                    f"WARNING: total_bpw={acct['total_bpw']:.3f} outside --target-bpw-range [{lo:.3f}, {hi:.3f}] "
                    "(pass --allow-bpw-outside-range to suppress)",
                    file=sys.stderr,
                )
        except ValueError:
            print(
                f"WARNING: invalid --target-bpw-range {args.target_bpw_range!r}",
                file=sys.stderr,
            )
    type_file = args.out + ".types.txt"
    # llama-quantize matches tensor-type patterns as unanchored regexes, so longer
    # names go first: per_layer_token_embd.weight must precede token_embd.weight.
    ordered = sorted(tensors, key=lambda t: (-len(t["name"]), t["name"]))
    with open(type_file, "w", encoding="utf-8") as f:
        for t in ordered:
            f.write(f"{t['name']}={choice[t['name']]}\n")
    print(f"wrote {type_file}")
    alloc_file = args.out + ".alloc.json"
    with open(alloc_file, "w", encoding="utf-8") as f:
        json.dump(
            {
                "accounting": acct,
                "types": {t["name"]: choice[t["name"]] for t in tensors},
            },
            f,
            indent=2,
            sort_keys=True,
        )
    print(f"wrote {alloc_file}")
    if args.dry_run:
        return

    exe = lambda n: llama_tool(args.llama_dir, n)
    log = open(args.out + ".log", "w", encoding="utf-8", errors="replace")
    best = None
    source_quantized = any(t["type_id"] not in (0, 1, 30) for t in tensors)
    if source_quantized:
        print(
            "NOTE: source contains already-quantized tensors (e.g. MXFP4 experts); passing --allow-requantize to llama-quantize"
        )
    if args.awq:
        awq_out = args.out + ".awq.gguf"
        awq_cmd = [
            sys.executable,
            os.path.join(HERE, "awq_scale.py"),
            "--model",
            model_path,
            "--out",
            awq_out,
            "--alpha",
            str(args.awq_alpha),
        ]
        if args.imatrix:
            awq_cmd += ["--imatrix", args.imatrix]
        run(awq_cmd, log)
        model_path = awq_out
    if args.gptq_stats:
        gptq_out = args.out + ".gptq.gguf"
        run(
            [
                sys.executable,
                os.path.join(HERE, "gptq_feedback.py"),
                "--model",
                model_path,
                "--stats",
                args.gptq_stats,
                "--out",
                gptq_out,
            ],
            log,
        )
        model_path = gptq_out
    ple_shard = None
    for it in range(args.max_iters):
        cmd = [exe("llama-quantize"), "--tensor-type-file", type_file]
        if source_quantized:
            cmd += ["--allow-requantize"]
        if args.imatrix:
            cmd += ["--imatrix", args.imatrix]
        if args.safeguards:
            cmd += ["--output-tensor-type", "Q6_K", "--token-embedding-type", "BF16"]
        default_type = "Q4_K" if (args.quality_4bit or args.asymmetric) else "IQ2_XXS"
        cmd += [model_path, args.out, default_type, "12"]
        run(cmd, log)
        size = os.path.getsize(args.out)
        result = {
            "iter": it,
            "size_bytes": size,
            "bpw": size * 8 / max(budget_params, 1),
            **acct,
        }
        if fallback_kind:
            result["fallback"] = fallback_kind

        model_path = args.out
        ple_shard = None
        if args.decouple_ngram:
            from HosoCompress.split_ngram import split_ple_from_gguf

            stem = args.out[:-5] if args.out.lower().endswith(".gguf") else args.out
            shard1 = stem + "-00001-of-00002.gguf"
            shard2 = stem + "-00002-of-00002.gguf"
            split_ple_from_gguf(args.out, shard1, shard2)
            os.remove(args.out)
            model_path = shard1
            ple_shard = shard2
            result["main_size_bytes"] = os.path.getsize(shard1)
            result["ple_size_bytes"] = os.path.getsize(shard2)
            result["main_shard"] = shard1
            result["ple_shard"] = shard2
            print(
                f"decoupled n-gram table -> {shard2} ({os.path.getsize(shard2) / 1e9:.2f} GB); main shard -> {shard1} ({os.path.getsize(shard1) / 1e9:.2f} GB)"
            )

        extra_model_args = ["--lazy-mode", "off"] if args.decouple_ngram else []

        if args.calibration:
            sample = args.out + ".ppl.txt"
            with open(args.calibration, "rb") as f, open(sample, "wb") as g:
                g.write(f.read(200_000))
            run(
                [
                    exe("llama-perplexity"),
                    "-m",
                    model_path,
                    "-f",
                    sample,
                    "-c",
                    "2048",
                    "-ngl",
                    "99",
                ]
                + extra_model_args,
                log,
            )
            # perplexity prints to stderr; rerun capture via log file parse
            log.flush()
            with open(args.out + ".log", encoding="utf-8", errors="replace") as f:
                txt = f.read()
            m = re.search(r"Final estimate: PPL = ([\d.]+)", txt)
            result["ppl"] = float(m.group(1)) if m else None
        # feedback: the top-10% most sensitive tensors that have a level left to upgrade
        upgrade_names = []
        for name in sorted(scores, key=lambda n: -scores[n]):
            if name in safeguarded:
                continue
            lad = ladders[kind_of(name)]
            cur = choice[name]
            if cur in lad and lad.index(cur) + 1 < len(lad):
                upgrade_names.append(name)
            if len(upgrade_names) >= max(1, len(tensors) // 10):
                break
        will_iterate = (
            it + 1 < args.max_iters
            and args.target_ppl is not None
            and result.get("ppl") is not None
            and result["ppl"] > args.target_ppl
            and bool(upgrade_names)
        )
        # the bench of an iteration that is not the final one is replaced by the next iteration's: skip it
        if not will_iterate and not args.skip_bench:
            bench_cmd = [
                exe("llama-bench"),
                "-m",
                model_path,
                "-d",
                "2048",
                "-p",
                "512",
                "-n",
                "128",
                "-r",
                "3",
                "-o",
                "json",
            ] + extra_model_args
            if args.bench_flash_attn:
                bench_cmd += ["-fa", args.bench_flash_attn]
            if args.bench_kv_quant:
                bench_cmd += ["-ctk", args.bench_kv_quant, "-ctv", args.bench_kv_quant]
            out = run(bench_cmd, log)
            try:
                bench = json.loads(out[out.index("[") :])
                result["pp_tps"] = next(b["avg_ts"] for b in bench if b["n_prompt"] > 0)
                result["tg_tps"] = next(b["avg_ts"] for b in bench if b["n_gen"] > 0)
            except Exception as e:
                result["bench_error"] = str(e)
        print(json.dumps(result, indent=2))
        best = result
        if not will_iterate:
            if (
                args.target_ppl is not None
                and result.get("ppl") is not None
                and result["ppl"] > args.target_ppl
                and not upgrade_names
            ):
                print(
                    f"PPL {result.get('ppl')} > target {args.target_ppl}: no tensor left to upgrade"
                )
            break
        for name in upgrade_names:
            lad = ladders[kind_of(name)]
            choice[name] = lad[lad.index(choice[name]) + 1]
        upgraded = len(upgrade_names)
        with open(type_file, "w", encoding="utf-8") as f:
            for t in ordered:
                f.write(f"{t['name']}={choice[t['name']]}\n")
        print(
            f"PPL {result.get('ppl')} > target {args.target_ppl}: upgraded {upgraded} tensors, iterating"
        )
    log.close()
    if args.mtp_draft or args.decouple_ngram or args.vision:
        mtp = [t for t in tensors if kind_of(t["name"]) == "mtp"]
        if args.mtp_draft and not mtp:
            print(
                "WARNING: --mtp-draft requested but no blk.40/.nextn tensors were found in this model"
            )
        launch = ["llama-server", "-m", model_path]
        if ple_shard:
            launch += ["--lazy-mode", "off"]
        if args.mtp_draft and mtp:
            launch += [
                "--spec-type",
                "draft-mtp",
                "--spec-draft-n-max",
                str(args.mtp_draft_max),
            ]
        launch += ["-ngl", "99", "-fa", "on"]
        print("LAUNCH:", " ".join(launch))
        if args.mtp_draft and mtp:
            print(f"  MTP layer: {len(mtp)} tensors quantized to Q4_K (blk.40)")
        if args.vision:
            print(
                f"  Vision tower: {len([t for t in tensors if kind_of(t['name']) == 'vision'])} tensors quantized"
            )
            print("  Launch with --mmproj <path-to-mmproj.gguf> to enable image input.")
    print("DONE", json.dumps(best))


if __name__ == "__main__":
    main()
