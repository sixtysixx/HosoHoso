"""Routing-frequency statistics of a Qwen4 pack from HosoHoso's own prompt reads (fallback for qwen4_expert_stats.py when
vLLM cannot run on the machine).

  qwen4_routing_from_pack.py --model PACK.hosohoso --engine bin/hosohoso.exe --gguf TOKENIZER.gguf --data DATA_DIR
      --out STATS.npz [--chat N] [--multi N] [--code N] [--maxlen 4096] [--engine-args "..."]

Renders the same calibration conversations qwen4_expert_stats.py uses (smoltalk chat, aya non-English, sc2 code) with
Qwen4's chat encoder and the tokenizer from the GGUF shard, serves them as prompts to `hosohoso --serve --dump-routing
COUNTS`, and saves `n_l` per layer: the tokens routed to each expert at the layer's router.  A stats file with only
`n_l` (no x2/h2) is accepted by checkpoint.expert_stats (uniform column weights) and by --prune-experts.
"""

import argparse
import glob
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import pathlib as _hv_path
import sys as _hv_sys

_hv_root = next(
    p
    for p in _hv_path.Path(__file__).resolve().parents
    if (p / "tools" / "HosoVerify" / "checks" / "python").is_dir()
)
_hv_sys.path.insert(0, str(_hv_root / "tools" / "HosoVerify" / "checks" / "python"))
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]


def conversations(data, n_chat, n_multi, n_code):
    import pandas as pd

    out = []
    df = pd.read_parquet(
        glob.glob(f"{data}/smoltalk/data/all/test-*.parquet")[0]
    ).sample(frac=1, random_state=1)
    for m in df["messages"][:n_chat]:
        out.append(
            [
                {"role": x["role"], "content": x["content"]}
                for x in m
                if x["role"] in ("user", "assistant", "system")
            ]
        )
    df = pd.read_parquet(glob.glob(f"{data}/aya/data/train-*.parquet")[0])
    df = df[(df["language_code"] != "eng") & (df["targets"].str.len() >= 200)].sample(
        frac=1, random_state=2
    )
    for r in df.head(n_multi).itertuples():
        out.append(
            [
                {"role": "user", "content": r.inputs},
                {"role": "assistant", "content": r.targets},
            ]
        )
    df = pd.read_parquet(glob.glob(f"{data}/sc2/data/train-*.parquet")[0]).sample(
        frac=1, random_state=3
    )
    for r in df.head(n_code).itertuples():
        out.append(
            [
                {"role": "user", "content": r.instruction},
                {"role": "assistant", "content": r.response},
            ]
        )
    return out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--model",
        required=True,
        help="the .hosohoso pack whose router routes the calibration prompts",
    )
    ap.add_argument(
        "--engine",
        default=str(ROOT / "bin" / "hosohoso.exe"),
        help="the hosohoso engine binary",
    )
    ap.add_argument(
        "--gguf",
        required=True,
        help="a GGUF file carrying the tokenizer (the first shard)",
    )
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True, help="the .npz to write (n_l per layer)")
    ap.add_argument("--chat", type=int, default=1200)
    ap.add_argument("--multi", type=int, default=800)
    ap.add_argument("--code", type=int, default=600)
    ap.add_argument("--maxlen", type=int, default=4096)
    ap.add_argument(
        "--engine-args", default="--resident-experts --pool-workers 12 --gpu 0"
    )
    a = ap.parse_args()

    from tokenizer import Tokenizer
    from server.models.qwen4 import Qwen4Template

    tok = Tokenizer.from_gguf(a.gguf)
    tpl = Qwen4Template()
    prompts = []
    for c in conversations(a.data, a.chat, a.multi, a.code):
        prompt, plain, cuts = tpl.render_spans(
            c, add_generation_prompt=False, reasoning_effort="off"
        )
        ids = tok.encode(prompt, parse_special=True, plain=plain, cuts=cuts)[: a.maxlen]
        if ids:
            prompts.append(ids)
    print(
        f"{len(prompts)} conversations, {sum(len(p) for p in prompts)} tokens",
        flush=True,
    )

    counts_path = a.out + ".counts"
    log_path = a.out + ".log"
    args = [
        a.engine,
        "--serve",
        "--model",
        a.model,
        "--dump-routing",
        counts_path,
        "--max-context",
        str(a.maxlen + 64),
    ] + a.engine_args.split()
    log = open(log_path, "wb")
    proc = subprocess.Popen(
        args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log
    )
    ready = False
    while True:
        line = proc.stdout.readline().decode("utf-8", "replace").rstrip("\r\n")
        if not line:
            break
        if line.startswith("READY"):
            ready = True
            break
    if not ready:
        proc.kill()
        raise SystemExit(f"engine did not reach READY (see {log_path})")

    t0 = time.time()
    done_tokens = 0
    for i, ids in enumerate(prompts):
        msg = "GEN 1 temperature=0 " + ",".join(map(str, ids)) + "\n"
        proc.stdin.write(msg.encode())
        proc.stdin.flush()
        while True:
            line = proc.stdout.readline().decode("utf-8", "replace").rstrip("\r\n")
            if not line:
                raise SystemExit(f"engine closed during prompt {i} (see {log_path})")
            if line.startswith("DONE"):
                break
            if line.startswith("ERR"):
                raise SystemExit(f"engine refused prompt {i}: {line}")
        done_tokens += len(ids)
        if (i + 1) % 25 == 0 or i + 1 == len(prompts):
            print(
                f"{i + 1}/{len(prompts)} prompts, {done_tokens} tokens, {time.time() - t0:.0f}s",
                flush=True,
            )
    proc.stdin.write(b"QUIT\n")
    proc.stdin.flush()
    proc.stdin.close()
    rc = proc.wait()
    log.close()
    if rc != 0:
        print(f"warning: engine exit code {rc} (see {log_path})", flush=True)

    raw = open(counts_path, "rb").read()
    version, n_layers, n_expert = struct.unpack_from("<III", raw, 0)
    if version != 1 or len(raw) != 12 + 8 * n_layers * n_expert:
        raise SystemExit(
            f"{counts_path}: unexpected header ({version}, {n_layers}, {n_expert}) and {len(raw)} bytes"
        )
    counts = (
        np.frombuffer(raw, dtype="<u8", offset=12)
        .reshape(n_layers, n_expert)
        .astype(np.float64)
    )
    np.savez(a.out, **{f"n_{l}": counts[l] for l in range(n_layers)})
    print(
        f"routed tokens per expert: min {counts.min():.0f}, median {np.median(counts):.0f}, max {counts.max():.0f}; "
        f"per layer sum {counts.sum(1).mean():.0f}"
    )


if __name__ == "__main__":
    main()
