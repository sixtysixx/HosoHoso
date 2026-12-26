#!/usr/bin/env python3
"""QLoRA fine-tune a HF causal-LM checkpoint and export a merged bf16 HF checkpoint.

Loads the snapshot (bf16 or bnb-4bit), attaches LoRA adapters, trains on a
JSONL corpus ({"text": ...} per line), evaluates mean loss on a validation
JSONL before/after training, saves the adapter, and optionally merges +
dequantizes to a bf16 HF checkpoint (the layout llama.cpp's
convert_hf_to_gguf.py expects). With --vision, the vision tower is loaded
normally and LoRA targets include it.

Dispatch is based on the checkpoint config's `model_type`:
  * `inkling2_loop`: Inkling2LoopForConditionalGeneration with the custom
    bnb-4bit expert loader, CPU offload of embeddings/head, and raw-key
    streaming export. Notes on this checkpoint (transformers 5.27.1,
    bitsandbytes 0.51):
      - The routed MoE experts are bare 3-D nn.Parameters stored as bnb NF4
        tensors (packed uint8 + quant_state stats). transformers only
        deserializes bnb tensors that belong to bnb.nn.Linear4bit modules, so
        the expert stacks are loaded here and run through bitsandbytes'
        per-expert 4-bit matmul kernel.
      - The vision tower is unused for text SFT by default and is kept on CPU
        to leave room for the 4-bit text backbone on a 16 GB GPU; pass
        --vision to load and train it.
      - The merged bf16 checkpoint is ~53 GB, so it is streamed to safetensors
        shards one/two decoder layers at a time.
  * `qwen4_moe`: Qwen4-35B-A3B text backbone trained as LoRA on BF16 dense
    layers. transformers stores the routed experts as fused 3-D parameters
    that bitsandbytes does not quantize (66 GB) and the n-gram table as 128
    BF16 shards (41 GB), so both load outside the model: the experts are
    NF4-quantized from the raw shards by load_qwen4_experts (part on GPU,
    the rest in CPU RAM), the n-gram table is read memory-mapped from the
    checkpoint (Qwen4DiskNGramEmbedding), and the merged export streams
    BF16 shards back out (_export_merged_qwen4). With --vision, the vision
    tower is loaded via AutoModelForImageTextToText and LoRA targets include
    it.
  * Everything else: generic AutoModelForCausalLM + AutoTokenizer QLoRA path
    with standard LoRA target modules and a save_pretrained merged export.

Heavy imports (torch / transformers / peft / bitsandbytes / safetensors) happen
inside main() and helpers so --help works on a bare interpreter.

Usage:
  python tools/HosoFinetune/train_knowledge.py --model <snapshot dir> \
      --train data/train.jsonl --val data/val.jsonl --out out/adapter \
      --export-dir out/merged --max-steps 50 [--vision]
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import logging
import math
import os
import shutil
import sys

TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "generation_config.json",
    "processor_config.json",
    "tokenizer.model",
)
EXPERT_ATTRS = ("gate_up_proj", "down_proj")
EXPERT_STAT_KEYS = (
    "quant_state.bitsandbytes__nf4",
    "absmax",
    "nested_absmax",
    "nested_quant_map",
    "quant_map",
)
QWEN4_TEXT_PREFIX = "model.language_model."
QWEN4_EXPERT_ATTRS = ("gate_up_proj", "down_proj")
QWEN4_NF4_BLOCKSIZE = 64


def _safetensors_file_index(model_dir: str) -> dict[str, str]:
    """Return the checkpoint's tensor name -> shard file map."""
    with open(
        os.path.join(model_dir, "model.safetensors.index.json"), encoding="utf-8"
    ) as f:
        return json.load(f)["weight_map"]


def _qwen4_quant_state(absmax, rows: int, cols: int, code):
    """Per-expert bnb QuantState for one flat NF4 expert slice."""
    import torch
    from bitsandbytes.functional import QuantState

    return QuantState(
        absmax=absmax.contiguous(),
        shape=torch.Size([rows, cols]),
        code=code,
        blocksize=QWEN4_NF4_BLOCKSIZE,
        quant_type="nf4",
        dtype=torch.bfloat16,
        offset=None,
        state2=None,
    )


def patch_qwen4_ple(model_dir: str) -> None:
    """Read the Qwen4 n-gram table from the checkpoint's memory-mapped shards.

    The table is ~41 GB in BF16 (128 safetensors shards). The checkpoint keys
    are the raw `ngram_embedding.shard_N.weight` tensors; the transformers
    loader would concatenate them into one ~95 GiB embedding, so the module
    drops its `weight` parameter and looks rows up from the files instead.
    """
    import mmap

    import torch
    import torch.nn as nn
    from transformers.models.qwen4_moe import modeling_qwen4_moe as m

    weight_map = _safetensors_file_index(model_dir)
    shard_keys = sorted(
        (k for k in weight_map if "ngram_embedding.shard_" in k),
        key=lambda k: int(k.rpartition("shard_")[2].partition(".")[0]),
    )
    if not shard_keys:
        raise ValueError(f"no ngram_embedding shard tensors in {model_dir}")
    handles: dict[str, list] = {}
    shards: list[tuple] = []
    for key in shard_keys:
        path = os.path.join(model_dir, weight_map[key])
        entry = handles.get(path)
        if entry is None:
            fh = open(path, "rb")
            mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            header_len = int.from_bytes(mm[:8], "little")
            header = json.loads(bytes(mm[8 : 8 + header_len]))
            entry = [fh, mm, 8 + header_len, header]
            handles[path] = entry
        _, mm, data_start, header = entry
        meta = header[key]
        rows, dim = (int(x) for x in meta["shape"])
        shards.append((mm, data_start + meta["data_offsets"][0], rows, dim))

    class Qwen4DiskNGramEmbedding(nn.Module):
        """nn.Embedding-like lookup over the memory-mapped n-gram shards."""

        def __init__(self, rows: int, dim: int, shards: list[tuple]):
            super().__init__()
            self.rows = rows
            self.dim = dim
            self.shards = shards
            bounds: list[int] = []
            total = 0
            for _, _, nrows, sdim in shards:
                if sdim != dim:
                    raise ValueError(
                        f"n-gram shard row width {sdim} != table width {dim}"
                    )
                total += nrows
                bounds.append(total)
            if rows > total:
                raise ValueError(
                    f"n-gram table has {rows} rows but the shards hold {total}"
                )
            self.bounds = bounds
            self._bounds_t = torch.tensor(bounds, dtype=torch.long, device="cpu")
            self._prev_t = torch.cat(
                [torch.zeros(1, dtype=torch.long, device="cpu"), self._bounds_t[:-1]]
            )
            # the PLE forward reads `.weight.device`; no table weight exists on the module
            self._probe = torch.empty(0)
            self._handles = list(handles.values())

        @property
        def weight(self):
            return self._probe

        def forward(self, ids):
            import numpy as np

            flat = ids.reshape(-1).to("cpu")
            shard_of = torch.searchsorted(self._bounds_t, flat, right=True)
            local = flat - self._prev_t[shard_of]
            out = torch.empty((flat.numel(), self.dim), dtype=torch.bfloat16)
            for s in shard_of.unique().tolist():
                mask = shard_of == s
                mm, offset, nrows, sdim = self.shards[s]
                view = np.frombuffer(
                    mm, dtype=np.uint16, count=nrows * sdim, offset=offset
                ).reshape(nrows, sdim)
                picked = view[local[mask].numpy()]
                out[mask] = torch.from_numpy(picked).view(torch.bfloat16)
            return out.view(*ids.shape, self.dim)

    orig_init = m.Qwen4MoeTextNGramEmbedding.__init__

    def init(self, config, embedding_dim, layer_idx, ple_layer_index=0):
        with torch.device("meta"):
            orig_init(self, config, embedding_dim, layer_idx, ple_layer_index)
        emb = self.ngram_embedding
        self.ngram_embedding = Qwen4DiskNGramEmbedding(
            int(emb.num_embeddings), int(emb.embedding_dim), shards
        )

    m.Qwen4MoeTextNGramEmbedding.__init__ = init


def patch_qwen4_experts() -> None:
    """Replace Qwen4MoeTextExperts with an NF4 4-bit expert implementation.

    The per-layer expert stacks live outside nn.Parameters (in `_q_experts`),
    so from_pretrained skips the checkpoint's `mlp.experts.*` tensors and
    load_qwen4_experts fills them from the raw shards afterwards.
    """
    import torch
    import torch.nn as nn
    from transformers.models.qwen4_moe import modeling_qwen4_moe as m

    Experts = m.Qwen4MoeTextExperts

    class Qwen4ExpertTensor:
        """4-bit NF4 expert stack (num_experts, rows, cols) with per-expert matmul."""

        def __init__(
            self,
            packed,
            scales,
            code,
            num_experts: int,
            rows: int,
            cols: int,
            offloaded: bool = False,
        ):
            self.packed = packed  # uint8 [num_experts, rows * cols // 2]
            self.scales = scales  # float32 [num_experts, rows * cols // 64]
            self.code = code
            self.num_experts = num_experts
            self.rows = rows
            self.cols = cols
            self.offloaded = offloaded

        def linear(self, x, i: int):
            import bitsandbytes as bnb

            if self.offloaded:
                return Qwen4OffloadMatmul.apply(
                    x, self.packed[i], self.scales[i], self.rows, self.cols, self.code
                )
            qs = _qwen4_quant_state(self.scales[i], self.rows, self.cols, self.code)
            return bnb.matmul_4bit(x, self.packed[i].view(-1, 1), quant_state=qs)

    class Qwen4OffloadMatmul(torch.autograd.Function):
        """Per-expert matmul over a CPU-resident expert slice.

        The GPU copies live only during the call; the backward copies and
        dequantizes the slice again instead of holding it from the forward.
        """

        @staticmethod
        def forward(ctx, x, packed_cpu, scales_cpu, rows, cols, code):
            import bitsandbytes as bnb

            dev = x.device
            code_dev = code if code.device == dev else code.to(dev, non_blocking=True)
            qs = _qwen4_quant_state(
                scales_cpu.to(dev, non_blocking=True), rows, cols, code_dev
            )
            out = bnb.matmul_4bit(
                x.detach(),
                packed_cpu.to(dev, non_blocking=True).view(-1, 1),
                quant_state=qs,
            )
            ctx.save_for_backward(packed_cpu, scales_cpu)
            ctx.dims = (rows, cols)
            ctx.code = code
            return out

        @staticmethod
        def backward(ctx, grad_out):
            from bitsandbytes.functional import dequantize_4bit

            packed_cpu, scales_cpu = ctx.saved_tensors
            rows, cols = ctx.dims
            dev = grad_out.device
            code_dev = (
                ctx.code
                if ctx.code.device == dev
                else ctx.code.to(dev, non_blocking=True)
            )
            qs = _qwen4_quant_state(
                scales_cpu.to(dev, non_blocking=True), rows, cols, code_dev
            )
            weight = dequantize_4bit(
                packed_cpu.to(dev, non_blocking=True).view(-1, 1), qs
            ).to(grad_out.dtype)
            return torch.matmul(grad_out, weight), None, None, None, None, None

    def init(self, config):
        nn.Module.__init__(self)
        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.act_fn = m.ACT2FN[config.hidden_act]
        self._q_experts = None
        # placeholders for the model's _init_weights; plain tensors are not Parameters,
        # so from_pretrained skips the checkpoint's expert stacks and load_qwen4_experts fills them
        self.gate_up_proj = torch.empty(0, dtype=torch.bfloat16)
        self.down_proj = torch.empty(0, dtype=torch.bfloat16)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        qe = self._q_experts
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            # Group token-expert pairs on CPU: one device sync per layer.
            idx_cpu = top_k_index.detach().to("cpu")
            n_tokens, top_k = idx_cpu.shape
            flat_experts = idx_cpu.reshape(-1)
            flat_tokens = torch.arange(n_tokens).repeat_interleave(top_k)
            flat_pos = torch.arange(top_k).repeat(n_tokens)
            order = torch.argsort(flat_experts, stable=True)
            sorted_experts = flat_experts[order]
            sorted_tokens = flat_tokens[order].to(hidden_states.device)
            sorted_pos = flat_pos[order].to(hidden_states.device)
            uniq, counts = torch.unique_consecutive(sorted_experts, return_counts=True)
            uniq_list = uniq.tolist()
            ends = torch.cumsum(counts, 0).tolist()
        start = 0
        for expert_idx, end in zip(uniq_list, ends):
            lo, hi = start, end
            start = end
            if expert_idx == self.num_experts:
                continue
            token_idx = sorted_tokens[lo:hi]
            top_k_pos = sorted_pos[lo:hi]
            current_state = hidden_states[token_idx]
            gate, up = (
                qe["gate_up_proj"].linear(current_state, expert_idx).chunk(2, dim=-1)
            )
            current_hidden_states = self.act_fn(gate) * up
            current_hidden_states = qe["down_proj"].linear(
                current_hidden_states, expert_idx
            )
            current_hidden_states = (
                current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            )
            final_hidden_states.index_add_(
                0, token_idx, current_hidden_states.to(final_hidden_states.dtype)
            )
        return final_hidden_states

    Experts.__init__ = init
    Experts.forward = forward
    Experts._expert_tensor_cls = Qwen4ExpertTensor


def _auto_qwen4_offload_layers(
    n_layers: int, device, reserve_gb: float = 4.5, per_layer_gb: float = 0.48
) -> int:
    """Estimate how many Qwen4 NF4 expert layers must stay on CPU for `device`.

    Measures current free VRAM after dense layers/PLE are placed on `device`,
    holds back `reserve_gb` for activations, LoRA states, and allocator
    headroom (seq_len=1024 with gradient checkpointing), and fits as many
    remaining NF4 expert stacks (~0.48 GB/layer) on GPU as possible.
    """
    import torch

    if getattr(device, "type", None) != "cuda" or not torch.cuda.is_available():
        return n_layers
    free_bytes, _total_bytes = torch.cuda.mem_get_info(device)
    available_gb = max(0.0, free_bytes / (1024**3) - reserve_gb)
    fit_on_gpu = int(available_gb // per_layer_gb)
    n_offload = max(0, min(n_layers, n_layers - fit_on_gpu))
    print(
        f"auto offload-experts: free={free_bytes / (1024**3):.2f} GiB, "
        f"reserve={reserve_gb:.1f} GiB, fit_gpu={n_layers - n_offload}/{n_layers} -> offload={n_offload}",
        flush=True,
    )
    return n_offload


def load_qwen4_experts(
    model, model_dir: str, device, offload_layers=None, double_quant: bool = False
) -> None:
    """Quantize the Qwen4 expert stacks to NF4 from the raw checkpoint shards.

    Each layer's fused gate_up_proj/down_proj stack [num_experts, rows, cols]
    is quantized as one tensor (NF4 blocks never cross an expert boundary) and
    split per expert. Layers in `offload_layers` keep the packed stack in CPU
    RAM; the rest hold it on `device`.
    """
    import torch
    from bitsandbytes.functional import quantize_4bit
    from safetensors import safe_open

    offload_layers = set(offload_layers or ())
    text = model.model
    weight_map = _safetensors_file_index(model_dir)
    ExpertTensor = type(text.layers[0].mlp.experts)._expert_tensor_cls
    for layer_idx, layer in enumerate(text.layers):
        experts = layer.mlp.experts
        offloaded = layer_idx in offload_layers
        qe = {}
        for attr in QWEN4_EXPERT_ATTRS:
            key = f"{QWEN4_TEXT_PREFIX}layers.{layer_idx}.mlp.experts.{attr}"
            with safe_open(
                os.path.join(model_dir, weight_map[key]), framework="pt", device="cpu"
            ) as f:
                w = f.get_tensor(key)
            ne, rows, cols = (int(x) for x in w.shape)
            w_dev = w.to(device)
            del w
            packed, qs = quantize_4bit(
                w_dev,
                quant_type="nf4",
                blocksize=QWEN4_NF4_BLOCKSIZE,
                compress_statistics=double_quant,
            )
            del w_dev
            per_expert = rows * cols // 2
            if packed.numel() != ne * per_expert:
                raise ValueError(
                    f"{key}: packed size {packed.numel()} != {ne} x {per_expert}"
                )
            packed = packed.view(ne, per_expert)
            scales = qs.absmax.view(ne, rows * cols // QWEN4_NF4_BLOCKSIZE)
            code = qs.code.to(device)
            if offloaded:
                packed_cpu = packed.cpu().contiguous()
                scales_cpu = scales.cpu().contiguous()
                if getattr(device, "type", None) == "cuda":
                    packed_cpu = packed_cpu.pin_memory()
                    scales_cpu = scales_cpu.pin_memory()
                qe[attr] = ExpertTensor(
                    packed_cpu, scales_cpu, code, ne, rows, cols, offloaded=True
                )
            else:
                qe[attr] = ExpertTensor(
                    packed.contiguous(), scales.contiguous(), code, ne, rows, cols
                )
        experts._q_experts = qe
        if torch.cuda.is_available():
            free_mem, _total_mem = torch.cuda.mem_get_info(device)
            if free_mem < 1536 * 1024 * 1024:
                torch.cuda.empty_cache()
    print(
        f"loaded {len(text.layers)} Qwen4 expert layers (NF4): {len(offload_layers)} on CPU, rest on {device}",
        flush=True,
    )


def generic_lora_targets(model) -> list[str] | str:
    """Pick standard attention/MLP projection names present in a generic causal LM."""
    candidates = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    present = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules()}
    targets = [c for c in candidates if c in present]
    return targets or "all-linear"


def inkling2_lora_targets(model) -> list[str]:
    """Pick text-backbone attention projection names present in an inkling2_loop model."""
    candidates = (
        "q_proj.linear",
        "k_proj.linear",
        "v_proj.linear",
        "o_proj.linear",
        "o_proj.gate_proj",
    )
    default_targets = list(candidates)
    text_prefix = "model.language_model."
    names = [name for name, _ in model.named_modules()]
    if any(n.startswith(text_prefix) for n in names):
        names = [n for n in names if n.startswith(text_prefix)]
    targets = [
        c for c in candidates if any(n == c or n.endswith("." + c) for n in names)
    ]
    return targets or default_targets


def _verify_merged_checkpoint(out_dir: str) -> None:
    """Check that a merged export has config.json and every indexed shard."""
    cfg = os.path.join(out_dir, "config.json")
    if not os.path.isfile(cfg):
        raise RuntimeError(f"merged export is incomplete: missing {cfg}")
    index_path = os.path.join(out_dir, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        with open(index_path, encoding="utf-8") as f:
            index = json.load(f)
        shards = sorted(set((index.get("weight_map") or {}).values()))
        if not shards:
            raise RuntimeError(
                f"merged export is incomplete: {index_path} lists no shards"
            )
        missing = [s for s in shards if not os.path.isfile(os.path.join(out_dir, s))]
        if missing:
            raise RuntimeError(
                f"merged export is incomplete: missing {len(missing)} shard(s): {', '.join(missing[:5])}"
            )
        return
    if not any(n.endswith(".safetensors") for n in os.listdir(out_dir)):
        raise RuntimeError(
            f"merged export is incomplete: no safetensors shard in {out_dir}"
        )


def export_merged(
    model,
    out_dir: str,
    base_model_dir: str | None = None,
    shard_bytes: int = 4_000_000_000,
    model_type: str | None = None,
    tokenizer=None,
) -> None:
    """Export to <out_dir>.partial, verify config.json and shards, then rename into out_dir."""
    final_dir = os.path.normpath(out_dir)
    staging_dir = final_dir + ".partial"
    if os.path.isdir(staging_dir):
        shutil.rmtree(staging_dir)
    try:
        if model_type == "inkling2_loop":
            _export_merged_inkling2(
                model, staging_dir, base_model_dir, shard_bytes, tokenizer=tokenizer
            )
        elif model_type == "qwen4_moe":
            _export_merged_qwen4(
                model, staging_dir, base_model_dir, shard_bytes, tokenizer=tokenizer
            )
        else:
            _export_merged_generic(model, staging_dir, base_model_dir, tokenizer)
        _verify_merged_checkpoint(staging_dir)
        if os.path.isdir(final_dir):
            shutil.rmtree(final_dir)
        elif os.path.exists(final_dir):
            os.remove(final_dir)
        os.rename(staging_dir, final_dir)
    except BaseException:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    print(f"EXPORT_DONE {final_dir}", flush=True)


def _qwen4_dequant_stack(et):
    """Dequantize one Qwen4ExpertTensor back to bf16 [num_experts, rows, cols] on CPU."""
    import torch
    from bitsandbytes.functional import dequantize_4bit

    packed = et.packed.reshape(-1, 1)
    scales = et.scales.reshape(-1)
    if packed.is_cuda:
        dev = packed.device
    elif torch.cuda.is_available():
        dev = torch.device("cuda:0")
    else:
        dev = torch.device("cpu")
    packed = packed.to(dev)
    scales = scales.to(dev)
    qs = _qwen4_quant_state_full(
        scales, et.num_experts, et.rows, et.cols, et.code.to(dev)
    )
    w = dequantize_4bit(packed, qs)
    w = w.to("cpu")
    if packed.device.type == "cuda":
        del packed, scales
        torch.cuda.empty_cache()
    return w


def _qwen4_quant_state_full(absmax, num_experts: int, rows: int, cols: int, code):
    """QuantState for a whole stacked NF4 expert tensor [num_experts, rows, cols]."""
    import torch
    from bitsandbytes.functional import QuantState

    return QuantState(
        absmax=absmax.contiguous(),
        shape=torch.Size([num_experts, rows, cols]),
        code=code,
        blocksize=QWEN4_NF4_BLOCKSIZE,
        quant_type="nf4",
        dtype=torch.bfloat16,
        offset=None,
        state2=None,
    )


def _export_merged_qwen4(
    model,
    out_dir: str,
    base_model_dir: str | None = None,
    shard_bytes: int = 4_000_000_000,
    tokenizer=None,
) -> None:
    """Write the Qwen4 LoRA result as a BF16 HF checkpoint in the base layout.

    State tensors are streamed to ~4 GB shards: dense BF16 weights (LoRA
    merged), expert stacks dequantized layer by layer, the n-gram table,
    MTP and vision tower tensors copied from the base checkpoint shards.
    Writes model.safetensors.index.json and prints EXPORT_DONE.
    """
    if not base_model_dir:
        raise ValueError("qwen4_moe export needs the base checkpoint directory")
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers.core_model_loading import revert_weight_conversion

    if not base_model_dir:
        raise ValueError("qwen4_moe export needs the base checkpoint directory")
    merged = model.merge_and_unload()
    merged.eval()
    text = merged.model
    weight_map = _safetensors_file_index(base_model_dir)

    os.makedirs(out_dir, exist_ok=True)
    for fn in os.listdir(out_dir):
        if fn.endswith(".safetensors") or fn == "model.safetensors.index.json":
            os.remove(os.path.join(out_dir, fn))

    shard_files: list[str] = []
    index_map: dict[str, str] = {}
    total_bytes = 0
    pending: dict = {}
    pending_bytes = 0

    def add_raw(key: str, tensor) -> None:
        nonlocal pending_bytes
        pending[key] = tensor.contiguous()
        pending_bytes += tensor.numel() * tensor.element_size()

    def flush() -> None:
        nonlocal pending, pending_bytes, total_bytes
        if not pending:
            return
        idx = len(shard_files) + 1
        name = f"shard-{idx:05d}.safetensors"
        save_file(pending, os.path.join(out_dir, name))
        for k, v in pending.items():
            index_map[k] = name
            total_bytes += v.numel() * v.element_size()
        shard_files.append(name)
        pending = {}
        pending_bytes = 0
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # dense weights and small buffers; the n-gram table is not in the state dict
    state = {
        name: tensor.detach().to("cpu") for name, tensor in merged.state_dict().items()
    }
    raw = revert_weight_conversion(merged, state)
    state.clear()
    for key in sorted(raw):
        add_raw(key, raw[key])
        if pending_bytes >= shard_bytes:
            flush()
    raw.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # expert stacks, dequantized per layer and released afterwards
    for layer_idx, layer in enumerate(text.layers):
        experts = layer.mlp.experts
        qe = experts._q_experts
        for attr in QWEN4_EXPERT_ATTRS:
            key = f"{QWEN4_TEXT_PREFIX}layers.{layer_idx}.mlp.experts.{attr}"
            w = _qwen4_dequant_stack(qe[attr])
            add_raw(key, w)
            del w
            if pending_bytes >= shard_bytes:
                flush()
        experts._q_experts = None
        qe.clear()

    # n-gram table, MTP and vision tensors come from the base checkpoint unchanged
    ngram_keys = sorted(
        (k for k in weight_map if "ngram_embedding.shard_" in k),
        key=lambda k: int(k.rpartition("shard_")[2].partition(".")[0]),
    )
    copy_keys = ngram_keys + sorted(
        k for k in weight_map if k.startswith(("mtp.", "model.visual."))
    )
    for key in copy_keys:
        # The mapped tensor pins its whole base shard (~4 GB) until freed; copy
        # it out so only the tensor bytes stay alive while the shard is pending.
        with safe_open(
            os.path.join(base_model_dir, weight_map[key]), framework="pt", device="cpu"
        ) as f:
            t = f.get_tensor(key).clone()
        add_raw(key, t)
        del t
        if pending_bytes >= shard_bytes:
            flush()
    flush()

    total = len(shard_files)
    renamed: dict[str, str] = {}
    for i, name in enumerate(shard_files, start=1):
        new = f"model-{i:05d}-of-{total:05d}.safetensors"
        os.rename(os.path.join(out_dir, name), os.path.join(out_dir, new))
        renamed[name] = new
    index_map = {k: renamed[v] for k, v in index_map.items()}
    with open(
        os.path.join(out_dir, "model.safetensors.index.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(
            {"metadata": {"total_size": total_bytes}, "weight_map": index_map},
            f,
            indent=2,
        )

    for name in os.listdir(base_model_dir):
        if name.endswith(".safetensors") or name == "model.safetensors.index.json":
            continue
        src = os.path.join(base_model_dir, name)
        dst = os.path.join(out_dir, name)
        if os.path.isdir(src):
            shutil.copytree(src, dst, dirs_exist_ok=True)
        elif os.path.isfile(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)
    if tokenizer is not None:
        base_has_tok_json = os.path.isfile(
            os.path.join(base_model_dir, "tokenizer.json")
        )
        base_has_tiktoken = os.path.isfile(
            os.path.join(base_model_dir, "tiktoken.model")
        )
        if base_has_tiktoken and not base_has_tok_json:
            # Keep the base checkpoint's tiktoken.model + tokenizer_config.json so
            # downstream converters (convert.py) see the exact qwen4 tokenizer layout.
            for fn in ("tokenizer_config.json",):
                src = os.path.join(base_model_dir, fn)
                if os.path.isfile(src):
                    shutil.copy2(src, os.path.join(out_dir, fn))
        else:
            tokenizer.save_pretrained(out_dir)

    print(
        f"wrote {total} shards ({total_bytes / 1e9:.1f} GB), {len(index_map)} tensors to {out_dir}",
        flush=True,
    )


def load_records(path: str) -> list[str]:
    records: list[str] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            text = json.loads(line).get("text") or ""
            if text:
                records.append(text)
    return records


def patch_inkling2_experts() -> None:
    """Replace Inkling2LoopExperts with a bnb-4bit expert implementation.

    The expert stacks are stored outside nn.Parameters (in `_q_experts`) so
    from_pretrained skips them; the placeholder Parameters keep the parameter
    names alive for peft/transformers bookkeeping.
    """
    import torch
    from transformers.models.inkling2_loop import modeling_inkling2_loop as m

    Experts = m.Inkling2LoopExperts

    def init(self, config):
        torch.nn.Module.__init__(self)
        self.num_experts = config.n_routed_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.gate_up_proj = torch.nn.Parameter(
            torch.empty(1, dtype=torch.bfloat16), requires_grad=False
        )
        self.down_proj = torch.nn.Parameter(
            torch.empty(1, dtype=torch.bfloat16), requires_grad=False
        )
        self.act_fn = m.Inkling2LoopSoftcappedSwiGLU(config)
        self._q_experts = None

    def forward(self, hidden_states, top_k_index, top_k_weights):
        qe = self._q_experts
        use = qe
        final_hidden_states = torch.zeros_like(hidden_states, dtype=torch.float32)
        num_experts = self.num_experts
        with torch.no_grad():
            # Group token-expert pairs on CPU: avoids one GPU sync per expert in the loop.
            idx_cpu = top_k_index.detach().to("cpu")
            n_tokens, top_k = idx_cpu.shape
            flat_experts = idx_cpu.reshape(-1)
            flat_tokens = torch.arange(n_tokens).repeat_interleave(top_k)
            flat_pos = torch.arange(top_k).repeat(n_tokens)
            order = torch.argsort(flat_experts, stable=True)
            sorted_experts = flat_experts[order]
            sorted_tokens = flat_tokens[order].to(hidden_states.device)
            sorted_pos = flat_pos[order].to(hidden_states.device)
            uniq, counts = torch.unique_consecutive(sorted_experts, return_counts=True)
            uniq_list = uniq.tolist()
            ends = torch.cumsum(counts, 0).tolist()
        start = 0
        for expert_idx, end in zip(uniq_list, ends):
            lo, hi = start, end
            start = end
            if expert_idx == num_experts:
                continue
            token_idx = sorted_tokens[lo:hi]
            top_k_pos = sorted_pos[lo:hi]
            current_state = hidden_states[token_idx]
            gate_up = use["gate_up_proj"].linear(current_state, expert_idx)
            current_hidden_states = self._apply_gate(gate_up)
            current_hidden_states = use["down_proj"].linear(
                current_hidden_states, expert_idx
            )
            current_hidden_states = (
                current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            )
            final_hidden_states.index_add_(
                0, token_idx, current_hidden_states.to(final_hidden_states.dtype)
            )
        del use
        return final_hidden_states.to(hidden_states.dtype)

    class OffloadedExpertMatmul(torch.autograd.Function):
        """Autograd wrapper for CPU-resident expert weights.

        The GPU copy lives only for the duration of the call; the backward
        re-copies the expert slice and dequantizes it, so no GPU memory is held
        between forward and backward (unlike bnb's MatMul4Bit ctx, which keeps
        the quantized weight alive until backward).
        """

        @staticmethod
        def forward(ctx, x, packed_cpu, qs_cpu):
            import bitsandbytes as bnb

            dev = x.device
            packed_gpu = packed_cpu.to(dev, non_blocking=True)
            qs_gpu = _qs_to_device(qs_cpu, dev)
            out = bnb.matmul_4bit(
                x.detach(), packed_gpu.view(-1, 1), quant_state=qs_gpu
            )
            ctx.save_for_backward(packed_cpu)
            ctx.qs_cpu = qs_cpu
            return out

        @staticmethod
        def backward(ctx, grad_out):
            from bitsandbytes.functional import dequantize_4bit

            (packed_cpu,) = ctx.saved_tensors
            dev = grad_out.device
            packed_gpu = packed_cpu.to(dev, non_blocking=True)
            qs_gpu = _qs_to_device(ctx.qs_cpu, dev)
            weight = dequantize_4bit(packed_gpu.view(-1, 1), qs_gpu).to(grad_out.dtype)
            grad_x = torch.matmul(grad_out, weight)
            return grad_x, None, None

    QExpertTensor._offload_autograd = OffloadedExpertMatmul.apply

    Experts.__init__ = init
    Experts.forward = forward


def _qs_to_device(qs, device):
    """Copy a CPU QuantState (possibly views of pinned tensors) to `device`."""
    import torch
    from bitsandbytes.functional import QuantState

    state2 = None
    if qs.state2 is not None:
        state2 = QuantState(
            absmax=qs.state2.absmax.to(device, non_blocking=True),
            blocksize=qs.state2.blocksize,
            code=qs.state2.code.to(device, non_blocking=True),
            dtype=qs.state2.dtype,
        )
    return QuantState(
        absmax=qs.absmax.to(device, non_blocking=True),
        shape=qs.shape,
        code=qs.code.to(device, non_blocking=True),
        blocksize=qs.blocksize,
        quant_type=qs.quant_type,
        dtype=qs.dtype,
        offset=qs.offset.to(device)
        if isinstance(qs.offset, torch.Tensor)
        else qs.offset,
        state2=state2,
    )


class QExpertTensor:
    """4-bit bnb expert stack (num_experts, rows, cols) with per-expert matmul."""

    _offload_autograd = None

    def __init__(self, packed, full_qs, num_experts: int, offloaded: bool = False):
        self.packed = packed
        self.full_qs = full_qs
        self.num_experts = num_experts
        self.offloaded = offloaded
        self.rows = int(full_qs.shape[1])
        self.cols = int(full_qs.shape[2])
        self._absmax_per = full_qs.absmax.numel() // num_experts
        self._nested_per = full_qs.state2.absmax.numel() // num_experts
        self._qs_cache: dict[int, object] = {}
        self._qs_cache_cpu: dict[int, object] = {}

    def _qs(self, i: int):
        qs = self._qs_cache.get(i)
        if qs is None:
            import torch
            from bitsandbytes.functional import QuantState

            fq = self.full_qs
            state2 = QuantState(
                absmax=fq.state2.absmax[
                    i * self._nested_per : (i + 1) * self._nested_per
                ].contiguous(),
                blocksize=fq.state2.blocksize,
                code=fq.state2.code,
                dtype=fq.state2.dtype,
            )
            qs = QuantState(
                absmax=fq.absmax[
                    i * self._absmax_per : (i + 1) * self._absmax_per
                ].contiguous(),
                shape=torch.Size([self.rows, self.cols]),
                code=fq.code,
                blocksize=fq.blocksize,
                quant_type=fq.quant_type,
                dtype=fq.dtype,
                offset=fq.offset,
                state2=state2,
            )
            self._qs_cache[i] = qs
        return qs

    def _qs_cpu(self, i: int):
        """Per-expert QuantState on CPU (views of the pinned stack stats)."""
        qs = self._qs_cache_cpu.get(i)
        if qs is None:
            import torch
            from bitsandbytes.functional import QuantState

            fq = self.full_qs
            state2 = QuantState(
                absmax=fq.state2.absmax[
                    i * self._nested_per : (i + 1) * self._nested_per
                ],
                blocksize=fq.state2.blocksize,
                code=fq.state2.code,
                dtype=fq.state2.dtype,
            )
            qs = QuantState(
                absmax=fq.absmax[i * self._absmax_per : (i + 1) * self._absmax_per],
                shape=torch.Size([self.rows, self.cols]),
                code=fq.code,
                blocksize=fq.blocksize,
                quant_type=fq.quant_type,
                dtype=fq.dtype,
                offset=fq.offset,
                state2=state2,
            )
            self._qs_cache_cpu[i] = qs
        return qs

    def linear(self, x, i: int):
        import bitsandbytes as bnb
        import torch

        if self.offloaded:
            qs = self._qs_cpu(i)
            if (
                self._offload_autograd is not None
                and torch.is_grad_enabled()
                and x.requires_grad
            ):
                return self._offload_autograd(x, self.packed[i], qs)
            dev = x.device
            packed_gpu = self.packed[i].to(dev, non_blocking=True)
            return bnb.matmul_4bit(
                x, packed_gpu.view(-1, 1), quant_state=_qs_to_device(qs, dev)
            )
        return bnb.matmul_4bit(x, self.packed[i].view(-1, 1), quant_state=self._qs(i))


def load_q_experts(model, model_dir: str, device, offload_layers=None) -> None:
    """Load the bnb-quantized expert stacks from the raw checkpoint shards.

    Layers in `offload_layers` stay in pinned CPU memory and are copied to the
    compute device on demand (frees ~0.5 GB GPU VRAM per layer).
    """
    import torch
    from bitsandbytes.functional import QuantState
    from safetensors import safe_open

    offload_layers = set(offload_layers or ())
    can_pin = torch.cuda.is_available()
    pin = (lambda t: t.pin_memory()) if can_pin else (lambda t: t)

    with open(
        os.path.join(model_dir, "model.safetensors.index.json"), encoding="utf-8"
    ) as f:
        weight_map = json.load(f)["weight_map"]

    text = model.model.language_model
    for layer_idx, layer in enumerate(text.layers):
        qe = {}
        offloaded = layer_idx in offload_layers
        for attr in EXPERT_ATTRS:
            key = f"model.llm.layers.{layer_idx}.mlp.experts.{attr}"
            with safe_open(
                os.path.join(model_dir, weight_map[key]), framework="pt", device="cpu"
            ) as f:
                packed = f.get_tensor(key)
                stats = {
                    f"{attr}.{name}": f.get_tensor(f"{key}.{name}")
                    for name in EXPERT_STAT_KEYS
                }
            full = QuantState.from_dict(stats, device="cpu")
            ne, rows, cols = (int(x) for x in full.shape)
            packed = packed.view(ne, rows, cols // 2)
            if offloaded:
                cpu_qs = QuantState(
                    absmax=pin(full.absmax),
                    shape=full.shape,
                    code=pin(full.code),
                    blocksize=full.blocksize,
                    quant_type=full.quant_type,
                    dtype=full.dtype,
                    offset=full.offset,
                    state2=QuantState(
                        absmax=pin(full.state2.absmax),
                        blocksize=full.state2.blocksize,
                        code=pin(full.state2.code),
                        dtype=full.state2.dtype,
                    ),
                )
                qe[attr] = QExpertTensor(pin(packed), cpu_qs, ne, offloaded=True)
                continue
            full_dev = QuantState(
                absmax=full.absmax.to(device),
                shape=full.shape,
                code=full.code.to(device),
                blocksize=full.blocksize,
                quant_type=full.quant_type,
                dtype=full.dtype,
                offset=full.offset.to(device)
                if isinstance(full.offset, torch.Tensor)
                else full.offset,
                state2=QuantState(
                    absmax=full.state2.absmax.to(device),
                    blocksize=full.state2.blocksize,
                    code=full.state2.code.to(device),
                    dtype=full.state2.dtype,
                ),
            )
            qe[attr] = QExpertTensor(packed.to(device), full_dev, ne)
        layer.mlp.experts._q_experts = qe


def offload_to_cpu(module, compute_device, return_to_device: bool = True) -> None:
    """Move a module to CPU and wrap its forward to shuttle tensors across devices.

    The 16-bit embedding and output head are ~0.9 GB each on a 16 GB GPU; the
    lookup and head matmul are cheap on CPU. accelerate hooks are removed so
    the module is not forced back to the GPU.
    """
    import torch
    from accelerate.hooks import remove_hook_from_module

    remove_hook_from_module(module, recurse=True)
    module.to("cpu")
    orig_forward = module.forward

    def forward(*args, **kwargs):
        weight = getattr(module, "weight", None)
        target_dtype = (
            weight.dtype
            if isinstance(weight, torch.Tensor) and weight.is_floating_point()
            else None
        )

        def _to_cpu(x):
            if not isinstance(x, torch.Tensor):
                return x
            if (
                target_dtype is not None
                and x.is_floating_point()
                and x.dtype != target_dtype
            ):
                return x.to(device="cpu", dtype=target_dtype)
            return x.to("cpu")

        args = [_to_cpu(a) for a in args]
        kwargs = {k: _to_cpu(v) for k, v in kwargs.items()}
        out = orig_forward(*args, **kwargs)
        if not return_to_device:
            return out
        if isinstance(out, tuple):
            return tuple(
                o.to(compute_device) if isinstance(o, torch.Tensor) else o for o in out
            )
        return out.to(compute_device) if isinstance(out, torch.Tensor) else out

    module.forward = forward


def _filtered_conversions(model) -> list:
    """Drop weight conversions that cannot be reversed (the bnb deserialize op).

    Weights are already dequantized to bf16 before export, so only the model's
    key renames/reshapes need to be reversed back to the raw checkpoint layout.
    """
    from transformers.core_model_loading import WeightConverter

    convs = getattr(model, "_weight_conversions", None) or []
    kept = []
    for c in convs:
        if isinstance(c, WeightConverter):
            try:
                for op in c.operations:
                    _ = op.reverse_op
            except NotImplementedError:
                continue
        kept.append(c)
    return kept


def _export_merged_generic(
    model, out_dir: str, base_model_dir: str | None = None, tokenizer=None
) -> None:
    import torch
    from bitsandbytes.functional import dequantize_4bit
    from bitsandbytes.nn import Linear4bit

    merged = model.merge_and_unload()
    n_deq = 0
    for _, module in merged.named_modules():
        if isinstance(module, Linear4bit):
            w = dequantize_4bit(module.weight.data, module.weight.quant_state).to(
                torch.bfloat16
            )
            module.weight = torch.nn.Parameter(w, requires_grad=False)
            module.quant_state = None
            n_deq += 1

    merged = merged.to("cpu")
    merged.config.use_cache = True
    os.makedirs(out_dir, exist_ok=True)
    merged.save_pretrained(out_dir, safe_serialization=True)
    if tokenizer is not None:
        tokenizer.save_pretrained(out_dir)
    elif base_model_dir:
        for name in TOKENIZER_FILES:
            src = os.path.join(base_model_dir, name)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(out_dir, name))

    print(
        f"dequantized {n_deq} bnb linear layers; wrote merged checkpoint to {out_dir}",
        flush=True,
    )


def _export_merged_inkling2(
    model,
    out_dir: str,
    base_model_dir: str | None = None,
    shard_bytes: int = 4_000_000_000,
    tokenizer=None,
) -> None:
    import torch
    from bitsandbytes.functional import dequantize_4bit
    from bitsandbytes.nn import Linear4bit
    from safetensors.torch import save_file
    from transformers.core_model_loading import revert_weight_conversion

    merged = model.merge_and_unload()
    merged._weight_conversions = _filtered_conversions(merged)

    n_deq = 0
    for _, module in merged.named_modules():
        if isinstance(module, Linear4bit):
            w = dequantize_4bit(module.weight.data, module.weight.quant_state).to(
                torch.bfloat16
            )
            module.weight = torch.nn.Parameter(w, requires_grad=False)
            module.quant_state = None
            n_deq += 1

    layers = merged.model.language_model.layers
    n_layers = len(layers)
    experts_store = {i: layer.mlp.experts._q_experts for i, layer in enumerate(layers)}

    for p in merged.parameters():
        if p.device.type in ("cpu", "meta"):
            continue
        p.data = p.data.cpu()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    os.makedirs(out_dir, exist_ok=True)
    for fn in os.listdir(out_dir):
        if fn.endswith(".safetensors") or fn == "model.safetensors.index.json":
            os.remove(os.path.join(out_dir, fn))

    state = {k: v for k, v in merged.state_dict().items() if v.device.type != "meta"}
    vision_raw: dict = {}
    if base_model_dir:
        from safetensors import safe_open

        with open(
            os.path.join(base_model_dir, "model.safetensors.index.json"),
            encoding="utf-8",
        ) as f:
            base_map = json.load(f)["weight_map"]
        by_shard: dict[str, list[str]] = {}
        for k, sh in base_map.items():
            if k.startswith("model.visual."):
                by_shard.setdefault(sh, []).append(k)
        for sh, keys in by_shard.items():
            with safe_open(
                os.path.join(base_model_dir, sh), framework="pt", device="cpu"
            ) as f:
                for k in keys:
                    vision_raw[k] = f.get_tensor(k)
    layer_prefixes = tuple(f"model.language_model.layers.{i}." for i in range(n_layers))
    placeholder_keys = {
        f"model.language_model.layers.{i}.mlp.experts.{a}"
        for i in range(n_layers)
        for a in EXPERT_ATTRS
    }

    shard_files: list[str] = []
    weight_map: dict[str, str] = {}
    total_bytes = 0

    def flush(tensors: dict) -> None:
        nonlocal total_bytes
        if not tensors:
            return
        raw = revert_weight_conversion(merged, tensors)
        seen_ptrs: set[int] = set()
        for k, v in list(raw.items()):
            ptr = v.untyped_storage().data_ptr()
            if ptr in seen_ptrs:
                raw[k] = v.clone()
            else:
                seen_ptrs.add(ptr)
            if not raw[k].is_contiguous():
                raw[k] = raw[k].contiguous()
        idx = len(shard_files) + 1
        fname = f"shard-{idx:05d}.safetensors"
        save_file(raw, os.path.join(out_dir, fname))
        for k, v in raw.items():
            weight_map[k] = fname
            total_bytes += v.numel() * v.element_size()
        raw.clear()
        tensors.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        shard_files.append(fname)

    # chunk 1: everything outside the decoder layers (embeddings, lm_head, vision, ...)
    first = {
        k: v
        for k, v in state.items()
        if not k.startswith(layer_prefixes) and k not in placeholder_keys
    }
    first.update(vision_raw)
    vision_raw.clear()
    flush(first)

    pending: dict = {}
    pending_bytes = 0
    for i in range(n_layers):
        prefix = f"model.language_model.layers.{i}."
        layer_chunk = {
            k: v
            for k, v in state.items()
            if k.startswith(prefix) and k not in placeholder_keys
        }
        qe = experts_store[i]
        for attr in EXPERT_ATTRS:
            qt = qe[attr]
            w = dequantize_4bit(qt.packed.reshape(-1, 1), qt.full_qs).to(torch.bfloat16)
            layer_chunk[f"{prefix}mlp.experts.{attr}"] = w.cpu()
            del w
            qt.packed = None
        experts_store[i] = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        for k, v in layer_chunk.items():
            pending_bytes += v.numel() * v.element_size()
        pending.update(layer_chunk)
        del layer_chunk
        if pending_bytes >= shard_bytes:
            flush(pending)
            pending = {}
            pending_bytes = 0
    flush(pending)

    total = len(shard_files)
    renamed = {}
    for i, fname in enumerate(shard_files, start=1):
        new = f"model-{i:05d}-of-{total:05d}.safetensors"
        os.rename(os.path.join(out_dir, fname), os.path.join(out_dir, new))
        renamed[fname] = new
    weight_map = {k: renamed[v] for k, v in weight_map.items()}
    with open(
        os.path.join(out_dir, "model.safetensors.index.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(
            {"metadata": {"total_size": total_bytes}, "weight_map": weight_map},
            f,
            indent=2,
        )

    cfg_path = os.path.join(out_dir, "config.json")
    src_cfg = (
        os.path.join(base_model_dir, "config.json") if base_model_dir else cfg_path
    )
    with open(src_cfg, encoding="utf-8") as f:
        cfg = json.load(f)
    cfg.pop("quantization_config", None)
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    if tokenizer is not None:
        tokenizer.save_pretrained(out_dir)
    elif base_model_dir:
        for name in TOKENIZER_FILES:
            src = os.path.join(base_model_dir, name)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(out_dir, name))
    if base_model_dir:
        for name in (
            "processor_config.json",
            "generation_config.json",
            "chat_template.jinja",
        ):
            src = os.path.join(base_model_dir, name)
            dst = os.path.join(out_dir, name)
            if os.path.isfile(src) and not os.path.isfile(dst):
                shutil.copy2(src, dst)
        tk = os.path.join(base_model_dir, "tiktoken")
        if os.path.isdir(tk):
            shutil.copytree(tk, os.path.join(out_dir, "tiktoken"), dirs_exist_ok=True)

    print(
        f"dequantized {n_deq} bnb linear layers; wrote {total} shards ({total_bytes / 1e9:.1f} GB)",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description="QLoRA fine-tune a HF causal-LM checkpoint and optionally export merged bf16"
    )
    ap.add_argument(
        "--model", required=True, help="HF snapshot dir (bf16 or bnb-4bit checkpoint)"
    )
    ap.add_argument(
        "--train", required=True, help="train JSONL ({'text': ...} per line)"
    )
    ap.add_argument(
        "--val", default=None, help="validation JSONL for base/tuned loss eval"
    )
    ap.add_argument("--out", required=True, help="adapter output dir")
    ap.add_argument("--export-dir", default=None, help="merged bf16 HF output dir")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--max-steps", type=int, default=100)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument(
        "--weight-decay",
        type=float,
        default=0.01,
        help="AdamW weight decay to reduce overfitting",
    )
    ap.add_argument("--lr-scheduler-type", default="cosine")
    ap.add_argument(
        "--attn-implementation",
        default=None,
        choices=["eager", "sdpa", "flash_attention_2"],
        help="attention kernel passed to from_pretrained (sdpa or flash_attention_2 on Ampere+); default: transformers auto-selection",
    )
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.1)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument(
        "--packing",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="pack short training records into seq-len chunks to cut padding (default: off)",
    )
    ap.add_argument(
        "--optim",
        default="auto",
        choices=[
            "auto",
            "adamw_torch_fused",
            "adamw_torch",
            "paged_adamw_8bit",
            "adamw_8bit",
        ],
        help="optimizer (default: auto: paged_adamw_8bit on CUDA, adamw_torch on CPU)",
    )
    ap.add_argument(
        "--max-grad-norm",
        type=float,
        default=1.0,
        help="gradient clipping norm (default: 1.0; 0.3-0.5 can tame QLoRA spikes)",
    )
    ap.add_argument(
        "--verbose",
        action="store_true",
        help="log training configuration, dataset stats, and evaluation decisions",
    )
    ap.add_argument("--eval-samples", type=int, default=16)
    ap.add_argument(
        "--eval-steps",
        type=int,
        default=None,
        help="evaluate and checkpoint every N steps when --val is provided (defaults to max_steps // (patience + 1))",
    )
    ap.add_argument(
        "--early-stopping-patience",
        type=int,
        default=2,
        help="stop after N evals without val_loss improvement when --val is provided (0 disables)",
    )
    ap.add_argument(
        "--no-stall",
        action="store_true",
        help="stop on non-finite or stalled loss, or diverging eval loss, and save the best checkpoint",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--offload-experts",
        type=str,
        default=None,
        help="layers whose expert stacks stay in CPU RAM (inkling2_loop default 15; qwen4_moe default: auto by free VRAM, or pass an int)",
    )
    ap.add_argument(
        "--train-router",
        action="store_true",
        help="allow LoRA adaptation on router gate weights (default: frozen on qwen4_moe)",
    )
    ap.add_argument(
        "--warn-quant-gap",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="warn when QLoRA runs on qwen4_moe about NF4 quantization sensitivity (default: on)",
    )
    ap.add_argument(
        "--vram-budget-gb",
        type=float,
        default=15.5,
        help="target peak VRAM budget in GiB for auto expert offload sizing (default: 15.5)",
    )
    ap.add_argument(
        "--ram-budget-gb",
        type=float,
        default=30.0,
        help="target host RAM budget in GiB for offload safety warnings (default: 30.0)",
    )
    ap.add_argument(
        "--expert-double-quant",
        action="store_true",
        help="enable bitsandbytes NF4 double quantization (compress_statistics=True) for Qwen4 experts",
    )
    ap.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help="path to a Trainer checkpoint dir (or 'auto' to pick the latest checkpoint-* in --out)",
    )
    ap.add_argument(
        "--export-only-adapter",
        default=None,
        help="skip training, load this saved PEFT adapter dir onto --model, and export merged bf16 to --export-dir",
    )
    ap.add_argument(
        "--assistant-only-loss",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="mask prompt tokens (labels=-100) before the assistant marker when present (default: enabled)",
    )
    ap.add_argument(
        "--vision",
        action="store_true",
        help="include the vision tower in training and export (Qwen4)",
    )
    args = ap.parse_args()
    if args.offload_experts is not None and args.offload_experts != "auto":
        try:
            args.offload_experts = int(args.offload_experts)
        except ValueError:
            ap.error(
                f"argument --offload-experts: expected an int or 'auto', got {args.offload_experts!r}"
            )

    import torch

    # Training does not use torch flop counting; silence the missing-triton notice.
    logging.getLogger("torch.utils.flop_counter").setLevel(logging.ERROR)
    import bitsandbytes  # noqa: F401  (registers bnb quantizers)
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainerCallback,
        TrainingArguments,
    )
    from peft import LoraConfig, PeftModel, get_peft_model

    # Only use HF_HUB_OFFLINE when loading a local checkpoint directory and the caller didn't opt in/out.
    if os.path.isdir(args.model) and "HF_HUB_OFFLINE" not in os.environ:
        os.environ["HF_HUB_OFFLINE"] = "1"

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        llm_int8_enable_fp32_cpu_offload=True,
    )
    config = AutoConfig.from_pretrained(args.model)
    model_type = getattr(config, "model_type", "")
    attn_kwargs = (
        {"attn_implementation": args.attn_implementation}
        if args.attn_implementation
        else {}
    )

    if model_type == "inkling2_loop":
        from transformers import Inkling2LoopForConditionalGeneration
        from accelerate.hooks import remove_hook_from_module

        patch_inkling2_experts()
        # The snapshot's config.json carries its own quantization_config with
        # llm_int8_enable_fp32_cpu_offload=false, and from_pretrained prefers the
        # model's config over the kwarg; override it so CPU placement is allowed,
        # but keep its llm_int8_skip_modules (the 16-bit modules in the checkpoint).
        orig_qc = dict(getattr(config, "quantization_config", None) or {})
        bnb_dict = bnb.to_dict()
        bnb_dict["llm_int8_skip_modules"] = orig_qc.get("llm_int8_skip_modules", [])
        config.quantization_config = bnb_dict

        use_triton_kernels = False
        if torch.cuda.is_available():
            try:
                import fla  # noqa: F401
                import triton  # noqa: F401

                use_triton_kernels = True
            except ImportError:
                pass
        model = Inkling2LoopForConditionalGeneration.from_pretrained(
            args.model,
            config=config,
            dtype=torch.bfloat16,
            device_map={"": 0} if args.vision else {"": 0, "model.vision_tower": "cpu"},
            ignore_mismatched_sizes=True,
            use_kernels=use_triton_kernels,
            **attn_kwargs,
        )
        loop_cfg = dict(getattr(config.text_config, "loop_config", None) or {})
        core_start = int(
            loop_cfg.get(
                "core_start", getattr(config.text_config, "loop_layer_index_start", 0)
            )
        )
        core_end = int(
            loop_cfg.get(
                "core_end", getattr(config.text_config, "loop_layer_index_end", 0)
            )
        )
        n_layers = int(config.text_config.num_hidden_layers)
        single_pass = [i for i in range(n_layers) if not (core_start <= i < core_end)]
        loop_layers = list(range(core_start, core_end))
        # Prefer single-pass layers (streamed once per forward), then loop-core layers.
        candidates = single_pass + loop_layers
        n_offload = (
            15
            if args.offload_experts is None or args.offload_experts == "auto"
            else args.offload_experts
        )
        offload_layers = set(candidates[: max(0, min(n_offload, len(candidates)))])
        load_q_experts(
            model, args.model, torch.device("cuda:0"), offload_layers=offload_layers
        )
        # accelerate's dispatch hooks move module outputs back to the input device,
        # which would pull the CPU-computed logits back onto the GPU. Everything we
        # use is on one device now, so drop the hooks (keep hf_device_map so
        # Trainer/accelerate do not try to .to() the model).
        remove_hook_from_module(model, recurse=True)
        compute_device = torch.device("cuda:0")
        offload_to_cpu(model.model.language_model.embed_tokens, compute_device)
        # Keep the 200k-vocab logits + cross-entropy on CPU: the fp32 logits are
        # ~0.8 GB at seq 1024 and would push the 16 GB GPU into shared memory.
        offload_to_cpu(model.lm_head, compute_device, return_to_device=False)
        orig_loss_fn = model.loss_function

        def cpu_loss_function(logits, labels, **kwargs):
            loss = orig_loss_fn(
                logits=logits, labels=labels.to(logits.device), **kwargs
            )
            return loss.to(compute_device) if isinstance(loss, torch.Tensor) else loss

        model.loss_function = cpu_loss_function
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Manual QLoRA prep (peft.prepare_model_for_kbit_training would upcast every
        # 16-bit parameter - embeddings, lm_head, vision tower - to fp32, adding
        # ~2.5 GB on a 16 GB GPU).
        for p in model.parameters():
            p.requires_grad = False
        model.enable_input_require_grads()
        model.activation_checkpointing_enable()
        model.config.use_cache = False

        lora = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=inkling2_lora_targets(model),
            task_type="CAUSAL_LM",
        )
    elif model_type == "qwen4_moe":
        # Transformers keeps the fused 3-D experts and the 41 GB n-gram table
        # out of bitsandbytes' reach; both are handled outside the modules.
        patch_qwen4_ple(args.model)
        patch_qwen4_experts()
        use_triton_kernels = False
        if torch.cuda.is_available():
            try:
                import fla  # noqa: F401
                import triton  # noqa: F401

                use_triton_kernels = True
            except ImportError:
                pass
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            config=config,
            dtype=torch.bfloat16,
            device_map={"": 0} if torch.cuda.is_available() else None,
            use_kernels=use_triton_kernels,
            **attn_kwargs,
        )
        if args.vision:
            from transformers import AutoModelForImageTextToText

            model = AutoModelForImageTextToText.from_pretrained(
                args.model,
                config=config,
                dtype=torch.bfloat16,
                device_map={"": 0} if torch.cuda.is_available() else None,
                use_kernels=use_triton_kernels,
                **attn_kwargs,
            )
        compute_device = (
            torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        )
        for layer in model.model.layers:
            ple = getattr(layer, "ple", None)
            if ple is not None:
                ple.to(compute_device)
                # Qwen4MoeTextNGramEmbedding multiplies shifted_tokens by layer_multipliers;
                # under offload/accelerate/PEFT hooks, ensure both input_ids and hashing
                # buffers reside on compute_device before entering forward().
                ple_emb = ple.ple_embedding
                # Qwen4MoeTextNGramEmbedding buffers are materialized during from_pretrained;
                # align them (and input_ids) onto compute_device if any hook left them on CPU.
                for name in (
                    "layer_multipliers",
                    "ngram_heads_vocab_sizes",
                    "ngram_heads_offsets",
                ):
                    t = getattr(ple_emb, name, None)
                    if isinstance(t, torch.Tensor) and t.device != compute_device:
                        setattr(ple_emb, name, t.to(compute_device))
                orig_ple_forward = ple_emb.forward

                def _ple_forward_on_device(
                    input_ids,
                    cache,
                    _orig=orig_ple_forward,
                    _mod=ple_emb,
                    _dev=compute_device,
                    **ple_kwargs,
                ):
                    if isinstance(input_ids, torch.Tensor) and input_ids.device != _dev:
                        input_ids = input_ids.to(_dev)
                    for name in (
                        "layer_multipliers",
                        "ngram_heads_vocab_sizes",
                        "ngram_heads_offsets",
                    ):
                        t = getattr(_mod, name, None)
                        if isinstance(t, torch.Tensor) and t.device != _dev:
                            setattr(_mod, name, t.to(_dev))
                    return _orig(input_ids, cache, **ple_kwargs)

                ple_emb.forward = _ple_forward_on_device
                # Under CUDA bf16 autocast, Qwen4MoeTextPLELayer promotes its output
                # to fp32 (via sum/div in the gate). Cast back so layers 1..39 and the
                # CPU-offloaded bf16 lm_head stay in hidden_states.dtype.
                orig_ple_layer_forward = ple.forward

                def _ple_layer_forward_dtype(
                    hidden_states, *ple_args, _orig=orig_ple_layer_forward, **ple_kwargs
                ):
                    out = _orig(hidden_states, *ple_args, **ple_kwargs)
                    if (
                        isinstance(out, torch.Tensor)
                        and hidden_states.is_floating_point()
                        and out.dtype != hidden_states.dtype
                    ):
                        return out.to(hidden_states.dtype)
                    return out

                ple.forward = _ple_layer_forward_dtype
        offload_to_cpu(model.model.embed_tokens, compute_device)
        # The 200k-vocab logits stay on CPU: bf16 logits at seq 1024 are ~0.5 GB.
        offload_to_cpu(model.lm_head, compute_device, return_to_device=False)
        # A single-device device_map gets no accelerate dispatch, so hf_device_map is
        # unset; without it Trainer/accelerator call model.to(device) and pull the
        # CPU-offloaded modules back onto the GPU.
        model.hf_device_map = {
            "": compute_device,
            "model.embed_tokens": "cpu",
            "lm_head": "cpu",
        }
        orig_loss_fn = model.loss_function

        def cpu_loss_function(logits, labels, *loss_args, **loss_kwargs):
            loss = orig_loss_fn(
                logits, labels.to(logits.device), *loss_args, **loss_kwargs
            )
            return loss.to(compute_device) if isinstance(loss, torch.Tensor) else loss

        model.loss_function = cpu_loss_function
        n_layers = len(model.model.layers)
        if args.warn_quant_gap:
            print(
                "WARNING: QLoRA on qwen4_moe uses NF4 expert quantization which is more "
                "sensitive than dense layers; consider BF16-offloaded training on 64 GB RAM "
                "hosts if quality gaps exceed tolerance.",
                flush=True,
            )
        if args.offload_experts is None or args.offload_experts == "auto":
            reserve_gb = 4.5
            if torch.cuda.is_available():
                _free_b, total_b = torch.cuda.mem_get_info(compute_device)
                total_gb = total_b / (1024**3)
                if total_gb > args.vram_budget_gb:
                    reserve_gb += total_gb - args.vram_budget_gb
            n_offload = _auto_qwen4_offload_layers(
                n_layers, compute_device, reserve_gb=reserve_gb
            )
        else:
            n_offload = args.offload_experts
        est_offload_gb = n_offload * 0.48
        if est_offload_gb > args.ram_budget_gb:
            print(
                f"WARNING: estimated offloaded experts ({est_offload_gb:.1f} GiB) exceed "
                f"--ram-budget-gb {args.ram_budget_gb:.1f} GiB",
                flush=True,
            )
        load_qwen4_experts(
            model,
            args.model,
            compute_device,
            offload_layers=range(min(n_offload, n_layers)),
            double_quant=args.expert_double_quant,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        for p in model.parameters():
            p.requires_grad = False
        model.enable_input_require_grads()
        model.activation_checkpointing_enable()
        model.config.use_cache = False

        if args.vision:
            lora_targets = ["linear"]
            lora_exclude = None
        elif args.train_router:
            lora_targets = "all-linear"
            lora_exclude = None
        else:
            lora_targets = [
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "in_proj_qkv",
                "in_proj_z",
                "in_proj_a",
                "in_proj_b",
                "out_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ]
            lora_exclude = r".*(mlp\.gate|ple|norm).*"
        lora_kwargs = dict(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=lora_targets,
            task_type="CAUSAL_LM",
        )
        if lora_exclude is not None:
            lora_kwargs["exclude_modules"] = lora_exclude
        lora = LoraConfig(**lora_kwargs)
    else:
        from peft import prepare_model_for_kbit_training

        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            config=config,
            quantization_config=bnb,
            dtype=torch.bfloat16,
            device_map={"": 0} if torch.cuda.is_available() else None,
            **attn_kwargs,
        )
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        model.config.use_cache = False

        lora = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=generic_lora_targets(model),
            task_type="CAUSAL_LM",
        )

    if args.export_only_adapter:
        if not args.export_dir:
            ap.error("--export-only-adapter requires --export-dir")
        # Hide hf_device_map while loading the adapter so PeftModel does not
        # re-dispatch CPU-offloaded modules onto CUDA.
        saved_map = model.__dict__.pop("hf_device_map", None)
        try:
            model = PeftModel.from_pretrained(
                model, args.export_only_adapter, is_trainable=False
            )
        finally:
            if saved_map is not None:
                model.__dict__["hf_device_map"] = saved_map
        print(
            f"loaded adapter for merge/export: {args.export_only_adapter}", flush=True
        )
        export_merged(
            model,
            args.export_dir,
            args.model,
            model_type=model_type,
            tokenizer=tokenizer,
        )
        return

    model = get_peft_model(model, lora)
    if model_type in ("qwen4_moe", "inkling2_loop"):
        # PeftModel.load_adapter() checks hf_device_map for "cpu" and calls
        # accelerate.dispatch_model(), which re-dispatches embed_tokens/lm_head
        # back onto cuda:0 and attaches AlignDevicesHook on top of our manual
        # offload_to_cpu() wrappers. Hide hf_device_map while loading adapter
        # weights (resume_from_checkpoint / load_best_model_at_end).
        orig_load_adapter = model.load_adapter

        def _load_adapter_keep_offload(*la_args, _orig=orig_load_adapter, **la_kwargs):
            base = model.get_base_model()
            saved_model_map = model.__dict__.pop("hf_device_map", None)
            saved_base_map = base.__dict__.pop("hf_device_map", None)
            try:
                return _orig(*la_args, **la_kwargs)
            finally:
                if saved_model_map is not None:
                    model.__dict__["hf_device_map"] = saved_model_map
                if saved_base_map is not None:
                    base.__dict__["hf_device_map"] = saved_base_map

        model.load_adapter = _load_adapter_keep_offload
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if model_type == "qwen4_moe" and not args.train_router:
        router_trainable = [
            n
            for n, p in model.named_parameters()
            if p.requires_grad and "mlp.gate" in n
        ]
        if router_trainable:
            raise RuntimeError(
                f"router weights unexpectedly trainable with --train-router=False: {router_trainable[:5]}"
            )
        print("verified: 0 router (mlp.gate) parameters trainable", flush=True)
    print(f"trainable LoRA params: {trainable / 1e6:.2f}M", flush=True)

    def _find_subsequence(seq: list[int], sub: list[int]) -> int:
        n, m = len(seq), len(sub)
        if m == 0 or m > n:
            return -1
        for idx in range(n - m, -1, -1):
            if seq[idx : idx + m] == sub:
                return idx
        return -1

    def _assistant_marker_ids() -> list[list[int]]:
        markers = []
        for s in (
            "<|im_start|>assistant\n",
            "<|start|>assistant to=user<|message|>",
            "<|start|>assistant<|message|>",
        ):
            ids = tokenizer(s, add_special_tokens=False)["input_ids"]
            if ids:
                markers.append(ids)
        return markers

    _markers = _assistant_marker_ids() if args.assistant_only_loss else []
    _label_stats = {"total": 0, "unmatched": 0}

    def _make_labels(ids: list[int]) -> list[int]:
        if not _markers:
            return list(ids)
        _label_stats["total"] += 1
        for mk in _markers:
            pos = _find_subsequence(ids, mk)
            if pos >= 0:
                start = pos + len(mk)
                if start < len(ids):
                    return [-100] * start + ids[start:]
        _label_stats["unmatched"] += 1
        return list(ids)

    def tokenize_corpus(texts: list[str]) -> list[list[int]]:
        """Tokenize the whole corpus once up front instead of per __getitem__ call."""
        batch = tokenizer(
            texts, truncation=True, max_length=args.seq_len, add_special_tokens=False
        )
        return [list(ids) for ids in batch["input_ids"]]

    class IdsDataset(torch.utils.data.Dataset):
        def __init__(
            self, records: list[list[int]], labels: list[list[int]] | None = None
        ):
            self.records = records
            self.labels = labels

        def __len__(self) -> int:
            return len(self.records)

        def __getitem__(self, i: int) -> dict:
            ids = self.records[i]
            lbls = self.labels[i] if self.labels is not None else _make_labels(ids)
            return {"input_ids": ids, "labels": lbls}

    def collate(batch: list[dict]) -> dict:
        max_len = max(len(b["input_ids"]) for b in batch)
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
        labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            if n == 0:
                continue
            input_ids[i, :n] = torch.tensor(b["input_ids"], dtype=torch.long)
            attention_mask[i, :n] = 1
            labels[i, :n] = torch.tensor(b["labels"], dtype=torch.long)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    def eval_loss(records: list[str], max_samples: int) -> float | None:
        if not records:
            return None
        model.eval()
        losses: list[float] = []
        with torch.no_grad():
            for text in records[:max_samples]:
                enc = tokenizer(
                    text,
                    truncation=True,
                    max_length=args.seq_len,
                    add_special_tokens=False,
                    return_tensors="pt",
                )
                ids = enc["input_ids"]
                if ids.shape[1] == 0:
                    continue
                device = (
                    torch.device("cuda:0")
                    if (model_type == "qwen4_moe" and torch.cuda.is_available())
                    else model.device
                )
                id_list = ids[0].tolist()
                lbls = torch.tensor(
                    [_make_labels(id_list)], dtype=torch.long, device=device
                )
                batch = {
                    "input_ids": ids.to(device),
                    "attention_mask": enc["attention_mask"].to(device),
                    "labels": lbls,
                }
                losses.append(float(model(**batch).loss.item()))
        model.train()
        return sum(losses) / len(losses) if losses else None

    train_texts = load_records(args.train)
    if not train_texts:
        print("error: no non-empty training records", file=sys.stderr)
        sys.exit(1)
    train_token_lists = tokenize_corpus(train_texts)
    if args.packing:
        sep_id = tokenizer.eos_token_id
        packed_ids: list[list[int]] = []
        packed_labels: list[list[int]] = []
        cur_ids: list[int] = []
        cur_labels: list[int] = []
        for ids in train_token_lists:
            if not ids:
                continue
            labels = _make_labels(ids)
            if len(ids) >= args.seq_len:
                packed_ids.append(ids[: args.seq_len])
                packed_labels.append(labels[: args.seq_len])
                continue
            extra = 1 if sep_id is not None else 0
            if cur_ids and len(cur_ids) + len(ids) + extra > args.seq_len:
                packed_ids.append(cur_ids)
                packed_labels.append(cur_labels)
                cur_ids, cur_labels = [], []
            cur_ids.extend(ids)
            cur_labels.extend(labels)
            if sep_id is not None:
                cur_ids.append(sep_id)
                cur_labels.append(-100)
            while len(cur_ids) >= args.seq_len:
                packed_ids.append(cur_ids[: args.seq_len])
                packed_labels.append(cur_labels[: args.seq_len])
                cur_ids, cur_labels = (
                    cur_ids[args.seq_len :],
                    cur_labels[args.seq_len :],
                )
        if len(cur_ids) >= 2 and any(lbl != -100 for lbl in cur_labels):
            packed_ids.append(cur_ids)
            packed_labels.append(cur_labels)
        train_ds = IdsDataset(packed_ids, packed_labels)
        print(
            f"packed {len(train_token_lists)} training records into {len(packed_ids)} sequences (seq-len {args.seq_len})",
            flush=True,
        )
    else:
        train_labels = [_make_labels(ids) for ids in train_token_lists]
        train_ds = IdsDataset(train_token_lists, train_labels)

    val_texts = load_records(args.val) if args.val else []
    if val_texts:
        val_token_lists = tokenize_corpus(val_texts[: args.eval_samples])
        val_labels = [_make_labels(ids) for ids in val_token_lists]
        eval_ds = IdsDataset(val_token_lists, val_labels)
    else:
        eval_ds = None
    if args.assistant_only_loss and _label_stats["unmatched"] > 0:
        print(
            f"WARNING: assistant-only loss fallback triggered on {_label_stats['unmatched']}/{_label_stats['total']} "
            "records (no assistant marker matched; full-sequence loss used)",
            flush=True,
        )
    eval_steps = None
    if eval_ds is not None:
        if args.eval_steps is not None:
            eval_steps = max(1, args.eval_steps)
        elif args.max_steps > 0:
            # Evaluate often enough for the patience window to fit inside max_steps.
            evals_per_run = (
                args.early_stopping_patience + 1
                if args.early_stopping_patience > 0
                else 4
            )
            eval_steps = max(1, args.max_steps // evals_per_run)
        else:
            eval_steps = 1

    if args.verbose:
        lengths = [len(ids) for ids in train_token_lists if ids]
        avg_len = sum(lengths) / len(lengths) if lengths else 0.0
        print(
            "TRAIN_VERBOSE "
            + json.dumps(
                {
                    "model_type": model_type,
                    "train_records": len(train_texts),
                    "avg_tokens": round(avg_len, 1),
                    "max_tokens": max(lengths, default=0),
                    "train_sequences": len(train_ds),
                    "val_records": len(val_texts),
                    "eval_samples": min(len(val_texts), args.eval_samples),
                    "eval_steps": eval_steps,
                    "packing": args.packing,
                    "seq_len": args.seq_len,
                    "max_steps": args.max_steps,
                    "lr": args.lr,
                    "warmup_ratio": args.warmup_ratio,
                    "lr_scheduler_type": args.lr_scheduler_type,
                    "grad_accum": args.grad_accum,
                    "lora_r": args.lora_r,
                    "lora_alpha": args.lora_alpha,
                    "lora_dropout": args.lora_dropout,
                    "weight_decay": args.weight_decay,
                    "max_grad_norm": args.max_grad_norm,
                    "early_stopping_patience": args.early_stopping_patience,
                    "no_stall": args.no_stall,
                    "attn_implementation": args.attn_implementation,
                    "torch": torch.__version__,
                    "cuda": torch.cuda.get_device_name(0)
                    if torch.cuda.is_available()
                    else None,
                }
            ),
            flush=True,
        )

    class TrainingGuardCallback(TrainerCallback):
        """Stop on overfitting, stalled progress, or divergent loss; keep the best checkpoint."""

        def __init__(
            self, patience: int, no_stall: bool, verbose: bool = False
        ) -> None:
            self.patience = patience
            self.no_stall = no_stall
            self.verbose = verbose
            self.best_loss: float | None = None
            self.best_step: int | None = None
            self.bad_evals = 0
            self.reason = "max_steps"
            self.last_train_loss: float | None = None
            self.train_loss_at_best: float | None = None
            self.recent_losses: list[float] = []

        def _halt(self, control, reason: str) -> None:
            self.reason = reason
            control.should_training_stop = True
            if self.verbose:
                print(f"TRAIN_STOP reason={reason}", flush=True)

        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs:
                return
            for key in ("loss", "grad_norm"):
                value = logs.get(key)
                if value is not None and not math.isfinite(float(value)):
                    self._halt(control, f"non_finite_{key}")
                    return
            loss = logs.get("loss")
            if loss is None or not math.isfinite(float(loss)):
                return
            self.last_train_loss = float(loss)
            if not self.no_stall:
                return
            self.recent_losses.append(float(loss))
            if len(self.recent_losses) > 25:
                self.recent_losses.pop(0)
            if (
                len(self.recent_losses) == 25
                and max(self.recent_losses) - min(self.recent_losses) < 1e-6
            ):
                self._halt(control, "stalled_loss")

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            if not metrics:
                return
            eval_loss = metrics.get("eval_loss")
            if eval_loss is None:
                return
            eval_loss = float(eval_loss)
            if not math.isfinite(eval_loss):
                self._halt(control, "non_finite_eval_loss")
                return
            if self.best_loss is None or eval_loss < self.best_loss:
                self.best_loss = eval_loss
                self.best_step = state.global_step
                self.train_loss_at_best = self.last_train_loss
                self.bad_evals = 0
                if self.verbose:
                    print(
                        f"TRAIN_EVAL step={state.global_step} eval_loss={eval_loss:.6f} best={self.best_loss:.6f}",
                        flush=True,
                    )
                return
            self.bad_evals += 1
            if self.verbose:
                print(
                    f"TRAIN_EVAL step={state.global_step} eval_loss={eval_loss:.6f} "
                    f"best={self.best_loss:.6f} bad_evals={self.bad_evals}/{self.patience}",
                    flush=True,
                )
            if (
                self.no_stall
                and eval_loss > self.best_loss * 1.5
                and eval_loss > self.best_loss + 0.5
            ):
                self._halt(control, "diverged_eval_loss")
                return
            if self.patience > 0 and self.bad_evals >= self.patience:
                overfitting = (
                    self.last_train_loss is not None
                    and self.train_loss_at_best is not None
                    and self.last_train_loss < self.train_loss_at_best - 1e-4
                )
                self._halt(control, "overfitting" if overfitting else "no_improvement")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    optim = args.optim
    if optim == "auto":
        optim = "paged_adamw_8bit" if torch.cuda.is_available() else "adamw_torch"
    ta_kwargs = dict(
        output_dir=args.out,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        lr_scheduler_type=args.lr_scheduler_type,
        max_steps=args.max_steps,
        max_grad_norm=args.max_grad_norm,
        bf16=True,
        logging_steps=1,
        report_to="none",
        optim=optim,
        dataloader_num_workers=0,
        remove_unused_columns=False,
    )
    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    # transformers 5 replaced warmup_ratio with a float ratio in warmup_steps.
    ta_kwargs["warmup_ratio" if "warmup_ratio" in ta_params else "warmup_steps"] = (
        args.warmup_ratio
    )
    # transformers 5 renamed gradient_checkpointing* to activation_checkpointing*.
    ckpt = (
        "activation_checkpointing"
        if "activation_checkpointing" in ta_params
        else "gradient_checkpointing"
    )
    ckpt_kwargs = f"{ckpt}_kwargs"
    ta_kwargs[ckpt] = True
    ta_kwargs[ckpt_kwargs] = {"use_reentrant": False}
    callbacks = []
    if eval_ds is not None:
        ta_kwargs.update(
            per_device_eval_batch_size=1,
            eval_strategy="steps",
            eval_steps=eval_steps,
            save_strategy="steps",
            save_steps=eval_steps,
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
        )
        callbacks.append(
            TrainingGuardCallback(
                args.early_stopping_patience, args.no_stall, args.verbose
            )
        )
    else:
        ta_kwargs["save_strategy"] = "no"

    training_args = TrainingArguments(**ta_kwargs)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collate,
        callbacks=callbacks,
    )

    resume_ckpt = args.resume_from_checkpoint
    if resume_ckpt == "auto":
        resume_ckpt = None
        if os.path.isdir(args.out):
            ckpts = []
            for name in os.listdir(args.out):
                if name.startswith("checkpoint-"):
                    step_str = name.split("-", 1)[1]
                    if step_str.isdigit() and os.path.isdir(
                        os.path.join(args.out, name)
                    ):
                        ckpts.append((int(step_str), os.path.join(args.out, name)))
            if ckpts:
                ckpts.sort()
                resume_ckpt = ckpts[-1][1]
                print(f"resuming from latest checkpoint: {resume_ckpt}", flush=True)
    elif resume_ckpt:
        print(f"resuming from checkpoint: {resume_ckpt}", flush=True)

    base_loss = None
    tuned_loss = None
    if val_texts:
        # The pre-training model (fresh adapter before any checkpoint load) gives the base loss,
        # including on resumed runs; ok stays null when it cannot be computed.
        base_loss = eval_loss(val_texts, args.eval_samples)

    trainer.train(resume_from_checkpoint=resume_ckpt)

    guard = callbacks[0] if callbacks else None
    stop_reason = guard.reason if guard is not None else "max_steps"
    best_eval_loss = guard.best_loss if guard is not None else None
    best_step = guard.best_step if guard is not None else None
    best_checkpoint = getattr(trainer.state, "best_model_checkpoint", None)
    if guard is not None:
        print(
            "TRAIN_GUARD "
            + json.dumps(
                {
                    "stop_reason": stop_reason,
                    "best_eval_loss": best_eval_loss,
                    "best_step": best_step,
                    "best_checkpoint": best_checkpoint,
                    "eval_steps": eval_steps,
                }
            ),
            flush=True,
        )
    if (
        guard is not None
        and best_checkpoint is None
        and stop_reason.startswith(("non_finite", "diverged", "stalled"))
    ):
        print(
            "TRAIN_ABORT "
            + json.dumps(
                {
                    "stop_reason": stop_reason,
                    "detail": "no valid best checkpoint to save",
                }
            ),
            file=sys.stderr,
            flush=True,
        )
        sys.exit(1)

    if val_texts:
        tuned_loss = eval_loss(val_texts, args.eval_samples)
    if args.no_stall and tuned_loss is not None and not math.isfinite(tuned_loss):
        print(
            "TRAIN_ABORT "
            + json.dumps(
                {
                    "stop_reason": "non_finite_tuned_eval_loss",
                    "detail": "refusing to export divergent adapter",
                }
            ),
            file=sys.stderr,
            flush=True,
        )
        sys.exit(1)

    peak_cuda_mb = None
    if torch.cuda.is_available():
        peak_cuda_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)

    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    if args.vision and model_type == "qwen4_moe":
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(args.model)
        processor.save_pretrained(args.out)

    if args.export_dir:
        export_merged(
            model,
            args.export_dir,
            args.model,
            model_type=model_type,
            tokenizer=tokenizer,
        )

    if not val_texts:
        ok = True
    elif tuned_loss is not None and base_loss is not None:
        ok = tuned_loss < base_loss
    else:
        ok = None
    print(
        "TRAIN_DONE "
        + json.dumps(
            {
                "base_eval_loss": base_loss,
                "tuned_eval_loss": tuned_loss,
                "trainable_params": trainable,
                "peak_cuda_mb": peak_cuda_mb,
                "stop_reason": stop_reason,
                "best_eval_loss": best_eval_loss,
                "best_step": best_step,
                "best_checkpoint": best_checkpoint,
                "eval_steps": eval_steps,
                "ok": ok,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
