#!/usr/bin/env python3
"""QLoRA fine-tune a HF causal-LM checkpoint and export a merged bf16 HF checkpoint.

Loads the snapshot (bf16 or bnb-4bit), attaches LoRA adapters, trains on a
JSONL corpus ({"text": ...} per line), evaluates mean loss on a validation
JSONL before/after training, saves the adapter, and optionally merges +
dequantizes to a bf16 HF checkpoint (the layout llama.cpp's
convert_hf_to_gguf.py expects).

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
      - The vision tower is unused for text SFT and is kept on CPU to leave
        room for the 4-bit text backbone on a 16 GB GPU.
      - The merged bf16 checkpoint is ~53 GB, so it is streamed to safetensors
        shards one/two decoder layers at a time.
  * Everything else: generic AutoModelForCausalLM + AutoTokenizer QLoRA path
    with standard LoRA target modules and a save_pretrained merged export.

Heavy imports (torch / transformers / peft / bitsandbytes / safetensors) happen
inside main() and helpers so --help works on a bare interpreter.

Usage:
  python tools/hosohoso/finetune/train_knowledge.py --model <snapshot dir> \
      --train data/train.jsonl --val data/val.jsonl --out out/adapter \
      --export-dir out/merged --max-steps 50
"""
from __future__ import annotations

import argparse
import gc
import json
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


def generic_lora_targets(model) -> list[str] | str:
    """Pick standard attention/MLP projection names present in a generic causal LM."""
    candidates = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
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
    targets = [c for c in candidates if any(n == c or n.endswith("." + c) for n in names)]
    return targets or default_targets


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
    import torch.nn.functional as F
    from transformers.models.inkling2_loop import modeling_inkling2_loop as m

    Experts = m.Inkling2LoopExperts

    def init(self, config):
        torch.nn.Module.__init__(self)
        self.num_experts = config.n_routed_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.gate_up_proj = torch.nn.Parameter(torch.empty(1, dtype=torch.bfloat16), requires_grad=False)
        self.down_proj = torch.nn.Parameter(torch.empty(1, dtype=torch.bfloat16), requires_grad=False)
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
            current_hidden_states = use["down_proj"].linear(current_hidden_states, expert_idx)
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))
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
            out = bnb.matmul_4bit(x.detach(), packed_gpu.view(-1, 1), quant_state=qs_gpu)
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
        offset=qs.offset.to(device) if isinstance(qs.offset, torch.Tensor) else qs.offset,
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
                absmax=fq.state2.absmax[i * self._nested_per : (i + 1) * self._nested_per].contiguous(),
                blocksize=fq.state2.blocksize,
                code=fq.state2.code,
                dtype=fq.state2.dtype,
            )
            qs = QuantState(
                absmax=fq.absmax[i * self._absmax_per : (i + 1) * self._absmax_per].contiguous(),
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
                absmax=fq.state2.absmax[i * self._nested_per : (i + 1) * self._nested_per],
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
            if self._offload_autograd is not None and torch.is_grad_enabled() and x.requires_grad:
                return self._offload_autograd(x, self.packed[i], qs)
            dev = x.device
            packed_gpu = self.packed[i].to(dev, non_blocking=True)
            return bnb.matmul_4bit(x, packed_gpu.view(-1, 1), quant_state=_qs_to_device(qs, dev))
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

    with open(os.path.join(model_dir, "model.safetensors.index.json"), encoding="utf-8") as f:
        weight_map = json.load(f)["weight_map"]

    text = model.model.language_model
    for layer_idx, layer in enumerate(text.layers):
        qe = {}
        offloaded = layer_idx in offload_layers
        for attr in EXPERT_ATTRS:
            key = f"model.llm.layers.{layer_idx}.mlp.experts.{attr}"
            with safe_open(os.path.join(model_dir, weight_map[key]), framework="pt", device="cpu") as f:
                packed = f.get_tensor(key)
                stats = {f"{attr}.{name}": f.get_tensor(f"{key}.{name}") for name in EXPERT_STAT_KEYS}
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
                offset=full.offset.to(device) if isinstance(full.offset, torch.Tensor) else full.offset,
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
        args = [a.to("cpu") if isinstance(a, torch.Tensor) else a for a in args]
        kwargs = {k: (v.to("cpu") if isinstance(v, torch.Tensor) else v) for k, v in kwargs.items()}
        out = orig_forward(*args, **kwargs)
        if not return_to_device:
            return out
        if isinstance(out, tuple):
            return tuple(o.to(compute_device) if isinstance(o, torch.Tensor) else o for o in out)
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


def export_merged(
    model,
    out_dir: str,
    base_model_dir: str | None = None,
    shard_bytes: int = 4_000_000_000,
    model_type: str | None = None,
    tokenizer=None,
) -> None:
    if model_type == "inkling2_loop":
        _export_merged_inkling2(model, out_dir, base_model_dir, shard_bytes, tokenizer=tokenizer)
    else:
        _export_merged_generic(model, out_dir, base_model_dir, tokenizer)


def _export_merged_generic(model, out_dir: str, base_model_dir: str | None = None, tokenizer=None) -> None:
    import torch
    from bitsandbytes.functional import dequantize_4bit
    from bitsandbytes.nn import Linear4bit

    merged = model.merge_and_unload()
    n_deq = 0
    for _, module in merged.named_modules():
        if isinstance(module, Linear4bit):
            w = dequantize_4bit(module.weight.data, module.weight.quant_state).to(torch.bfloat16)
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

    print(f"dequantized {n_deq} bnb linear layers; wrote merged checkpoint to {out_dir}", flush=True)
    print(f"EXPORT_DONE {out_dir}", flush=True)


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
            w = dequantize_4bit(module.weight.data, module.weight.quant_state).to(torch.bfloat16)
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
        with open(os.path.join(base_model_dir, "model.safetensors.index.json"), encoding="utf-8") as f:
            base_map = json.load(f)["weight_map"]
        by_shard: dict[str, list[str]] = {}
        for k, sh in base_map.items():
            if k.startswith("model.visual."):
                by_shard.setdefault(sh, []).append(k)
        for sh, keys in by_shard.items():
            with safe_open(os.path.join(base_model_dir, sh), framework="pt", device="cpu") as f:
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
    first = {k: v for k, v in state.items() if not k.startswith(layer_prefixes) and k not in placeholder_keys}
    first.update(vision_raw)
    vision_raw.clear()
    flush(first)

    pending: dict = {}
    pending_bytes = 0
    for i in range(n_layers):
        prefix = f"model.language_model.layers.{i}."
        layer_chunk = {
            k: v for k, v in state.items() if k.startswith(prefix) and k not in placeholder_keys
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
    with open(os.path.join(out_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump({"metadata": {"total_size": total_bytes}, "weight_map": weight_map}, f, indent=2)

    cfg_path = os.path.join(out_dir, "config.json")
    src_cfg = os.path.join(base_model_dir, "config.json") if base_model_dir else cfg_path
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
        for name in ("processor_config.json", "generation_config.json", "chat_template.jinja"):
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
    print(f"EXPORT_DONE {out_dir}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="QLoRA fine-tune a HF causal-LM checkpoint and optionally export merged bf16")
    ap.add_argument("--model", required=True, help="HF snapshot dir (bf16 or bnb-4bit checkpoint)")
    ap.add_argument("--train", required=True, help="train JSONL ({'text': ...} per line)")
    ap.add_argument("--val", default=None, help="validation JSONL for base/tuned loss eval")
    ap.add_argument("--out", required=True, help="adapter output dir")
    ap.add_argument("--export-dir", default=None, help="merged bf16 HF output dir")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--max-steps", type=int, default=50)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--lr-scheduler-type", default="cosine")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--eval-samples", type=int, default=16)
    ap.add_argument("--eval-steps", type=int, default=None,
                    help="evaluate and checkpoint every N steps when --val is provided (defaults to max(1, max_steps // 4))")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--offload-experts", type=int, default=15,
                    help="inkling2_loop only: layers whose expert stacks stay in pinned CPU memory (single-pass layers first)")
    args = ap.parse_args()

    import torch
    import bitsandbytes  # noqa: F401  (registers bnb quantizers)
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(args.seed)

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

        model = Inkling2LoopForConditionalGeneration.from_pretrained(
            args.model,
            config=config,
            dtype=torch.bfloat16,
            device_map={"": 0, "model.vision_tower": "cpu"},
            ignore_mismatched_sizes=True,
            use_kernels=False,
        )
        loop_cfg = dict(getattr(config.text_config, "loop_config", None) or {})
        core_start = int(loop_cfg.get("core_start", getattr(config.text_config, "loop_layer_index_start", 0)))
        core_end = int(loop_cfg.get("core_end", getattr(config.text_config, "loop_layer_index_end", 0)))
        n_layers = int(config.text_config.num_hidden_layers)
        single_pass = [i for i in range(n_layers) if not (core_start <= i < core_end)]
        loop_layers = list(range(core_start, core_end))
        # Prefer single-pass layers (streamed once per forward), then loop-core layers.
        candidates = single_pass + loop_layers
        offload_layers = set(candidates[: max(0, min(args.offload_experts, len(candidates)))])
        load_q_experts(model, args.model, torch.device("cuda:0"), offload_layers=offload_layers)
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
            loss = orig_loss_fn(logits=logits, labels=labels.to(logits.device), **kwargs)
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
    else:
        from peft import prepare_model_for_kbit_training

        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            config=config,
            quantization_config=bnb,
            dtype=torch.bfloat16,
            device_map={"": 0} if torch.cuda.is_available() else None,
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

    model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable LoRA params: {trainable / 1e6:.2f}M", flush=True)

    class JsonlTextDataset(torch.utils.data.Dataset):
        def __init__(self, texts: list[str]):
            self.texts = texts

        def __len__(self) -> int:
            return len(self.texts)

        def __getitem__(self, i: int) -> dict:
            ids = tokenizer(
                self.texts[i],
                truncation=True,
                max_length=args.seq_len,
                add_special_tokens=False,
            )["input_ids"]
            return {"input_ids": ids, "labels": list(ids)}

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
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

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
                device = model.device
                batch = {
                    "input_ids": ids.to(device),
                    "attention_mask": enc["attention_mask"].to(device),
                    "labels": ids.to(device),
                }
                losses.append(float(model(**batch).loss.item()))
        model.train()
        return sum(losses) / len(losses) if losses else None

    train_texts = load_records(args.train)
    if not train_texts:
        print("error: no non-empty training records", file=sys.stderr)
        sys.exit(1)
    train_ds = JsonlTextDataset(train_texts)

    val_texts = load_records(args.val) if args.val else []
    eval_ds = JsonlTextDataset(val_texts[: args.eval_samples]) if val_texts else None
    eval_steps = None
    if eval_ds is not None:
        if args.eval_steps is not None:
            eval_steps = max(1, args.eval_steps)
        elif args.max_steps > 0:
            eval_steps = max(1, args.max_steps // 4)
        else:
            eval_steps = 1

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    ta_kwargs = dict(
        output_dir=args.out,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type=args.lr_scheduler_type,
        warmup_steps=args.warmup_ratio,
        max_steps=args.max_steps,
        bf16=True,
        logging_steps=1,
        report_to="none",
        gradient_checkpointing=True,
        optim="adamw_torch",
        seed=args.seed,
        dataloader_num_workers=0,
        remove_unused_columns=False,
    )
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
    else:
        ta_kwargs["save_strategy"] = "no"

    training_args = TrainingArguments(**ta_kwargs)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collate,
    )

    base_loss = None
    tuned_loss = None
    if val_texts:
        base_loss = eval_loss(val_texts, args.eval_samples)

    trainer.train()

    if val_texts:
        tuned_loss = eval_loss(val_texts, args.eval_samples)

    peak_cuda_mb = None
    if torch.cuda.is_available():
        peak_cuda_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)

    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)

    if args.export_dir:
        export_merged(model, args.export_dir, args.model, model_type=model_type, tokenizer=tokenizer)

    ok = (tuned_loss is not None and base_loss is not None and tuned_loss < base_loss) if val_texts else True
    print(
        "TRAIN_DONE "
        + json.dumps(
            {
                "base_eval_loss": base_loss,
                "tuned_eval_loss": tuned_loss,
                "trainable_params": trainable,
                "peak_cuda_mb": peak_cuda_mb,
                "ok": ok,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
