"""Command line interface for hosoforge: python -m hosoforge <command> ..."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import typing as t

from .allocate import AllocationError, allocate_file
from .arch import ArchitectureError, detect_architecture, validate_source_tensors
from .calib import DEFAULT_ACT_TAU, DEFAULT_SKETCH_DIM, tokenize_calibration
from .convert import build_plan, convert_model
from .gguf_io import GGUFError, GGUFReader
from .oracle import OracleError, evaluate_oracle
from .partition import PartitionError
from .prove import ProofError, exact_proof
from .router import RouterError
from .schema import (
    FORMAT_KEY,
    LAYOUT_KEY,
    OUTPUT_ARCH,
    assert_qwen35moe_meta,
    read_layout,
    validate_moe_tensors,
)
from .utilization import UtilizationError


def _write_json(path: str | pathlib.Path | None, data: dict[str, t.Any]) -> None:
    if path is None:
        return
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _add_plan_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--experts", type=int, default=8)
    p.add_argument(
        "--top-k", default="2", help="scalar or comma-separated per-layer vector"
    )
    p.add_argument("--shared-fraction", type=float, default=0.10)
    p.add_argument("--shared-expert-width", type=int, default=None)
    p.add_argument(
        "--grouping", choices=("activation", "norm", "contiguous"), default="activation"
    )
    p.add_argument("--utilization-budget", type=int, default=None)
    p.add_argument("--min-k", type=int, default=1)
    p.add_argument("--max-k", type=int, default=None)
    p.add_argument("--calib", default=None, help="calibration text or token-id file")
    p.add_argument(
        "--calib-stats", default=None, help="pre-dumped activation stats NPZ/JSON"
    )
    p.add_argument("--max-calib-tokens", type=int, default=128)
    p.add_argument("--sketch-dim", type=int, default=DEFAULT_SKETCH_DIM)
    p.add_argument("--act-tau", type=float, default=DEFAULT_ACT_TAU)
    p.add_argument(
        "--router-mode",
        choices=("analytical", "uniform", "random"),
        default="analytical",
    )
    p.add_argument("--router-scale", type=float, default=1.0)
    p.add_argument("--config", default=None, help="optional Hugging Face config.json")
    p.add_argument(
        "--skip-vision",
        action="store_true",
        default=None,
        help="skip vision weights in FFN partitioning (default on for muse_glimmer)",
    )
    p.add_argument(
        "--mmproj", default=None, help="optional vision projector GGUF passthrough"
    )
    p.add_argument("--backend", choices=("auto", "numpy", "torch"), default="numpy")


def cmd_plan(a: argparse.Namespace) -> int:
    from .memory import MemoryTracker

    tracker = MemoryTracker()
    reader = GGUFReader(a.src)
    try:
        info = detect_architecture(reader, config=a.config)
        plan = build_plan(
            reader,
            info,
            src_path=a.src,
            experts=a.experts,
            top_k=a.top_k,
            shared_fraction=a.shared_fraction,
            shared_expert_width=a.shared_expert_width,
            grouping=a.grouping,
            utilization_budget=a.utilization_budget,
            min_k=a.min_k,
            max_k=a.max_k,
            calib=a.calib,
            calib_stats=a.calib_stats,
            max_calib_tokens=a.max_calib_tokens,
            router_mode=a.router_mode,
            router_scale=a.router_scale,
            seed=a.seed,
            sketch_dim=a.sketch_dim,
            act_tau=a.act_tau,
            skip_vision=a.skip_vision,
            backend=a.backend,
            tracker=tracker,
        )
        report = plan.plan_report(tracker)
    finally:
        reader.close()
    _write_json(a.json_out, report)
    print(
        f"plan: {info.arch} {info.n_layers} layers, {a.experts} experts, top_k {report['top_k_sum']} slots, "
        f"shared widths {report['layers'][0]['shared_width']}..{max(x['shared_width'] for x in report['layers'])}, "
        f"padded width {max(x['padded_width'] for x in report['layers'])}"
    )
    if a.json_out:
        print(f"wrote {a.json_out}")
    return 0


def cmd_convert(a: argparse.Namespace) -> int:
    report = convert_model(
        a.src,
        a.out,
        experts=a.experts,
        top_k=a.top_k,
        shared_fraction=a.shared_fraction,
        shared_expert_width=a.shared_expert_width,
        grouping=a.grouping,
        utilization_budget=a.utilization_budget,
        min_k=a.min_k,
        max_k=a.max_k,
        calib=a.calib,
        calib_stats=a.calib_stats,
        max_calib_tokens=a.max_calib_tokens,
        router_mode=a.router_mode,
        router_scale=a.router_scale,
        seed=a.seed,
        sketch_dim=a.sketch_dim,
        act_tau=a.act_tau,
        skip_vision=a.skip_vision,
        mmproj=a.mmproj,
        config=a.config,
        output_dtype=a.output_dtype,
        shared_dtype=a.shared_dtype,
        router_dtype=a.router_dtype,
        budget_bytes=a.budget_bytes,
        max_dtype=a.max_dtype,
        strict_proof=a.strict_proof,
        max_quant_mse=a.max_quant_mse,
        emit_lora_config=a.emit_lora_config,
        save_calib_stats_path=a.save_calib_stats,
        report_memory=a.report_memory,
        force=a.force,
        backend=a.backend,
    )
    if a.allocation_out and report.get("allocation") is not None:
        _write_json(a.allocation_out, report["allocation"])
    _write_json(a.json_out, report)
    print(
        f"convert: wrote {a.out} ({report['output_bytes']} bytes, {report['tensors_written']} tensors); "
        f"exact proof passed={report['proof']['passed']} max_abs={report['proof']['aggregate']['max_abs_err']:.3g}"
    )
    if report.get("allocation") is not None:
        al = report["allocation"]
        print(
            f"  allocation: total {al['total_bytes']} bytes / budget {al['budget_bytes']}, "
            f"shared {al['shared_dtype']}, routed histogram {al['dtype_histogram']}"
        )
    if a.report_memory:
        m = report["memory"]
        print(
            f"  memory: peak RSS {m['peak_rss_mib']} MiB, peak live FFN {m['peak_live_ffn_mib']} MiB"
        )
    if a.emit_lora_config:
        print(f"  wrote LoRA router config {a.emit_lora_config}")
    if a.json_out:
        print(f"wrote {a.json_out}")
    return 0


def cmd_prove(a: argparse.Namespace) -> int:
    report = exact_proof(
        a.src, a.out, seed=a.seed, samples=a.samples, tol=a.tol, rtol=a.rtol
    )
    _write_json(a.json_out, report)
    agg = report["aggregate"]
    print(
        f"prove: passed={report['passed']} max_abs_err={agg['max_abs_err']:.3g} rel_err={agg['rel_err']:.3g} "
        f"(tol {a.tol:g}, rtol {a.rtol:g}, {len(report['layers'])} layers)"
    )
    if not report["passed"]:
        print("hosoforge: error: exact reconstruction proof failed", file=sys.stderr)
        return 1
    return 0


def cmd_oracle(a: argparse.Namespace) -> int:
    report = evaluate_oracle(
        a.out,
        tokens=a.tokens,
        compare=a.compare,
        seed=a.seed,
        max_combinations=a.max_combinations,
    )
    _write_json(a.json_out, report)
    agg = report["aggregate"]
    msg = (
        f"oracle: {report['expert_count']} experts, {a.tokens} tokens; "
        f"oracle mse {agg['oracle']['mse']:.6g} cosine {agg['oracle']['cosine_similarity']:.6f}"
    )
    if a.compare:
        msg += (
            f"; analytical mse {agg['analytical']['mse']:.6g} cosine {agg['analytical']['cosine_similarity']:.6f}; "
            f"gap {agg['relative_gap_pct']:.3f}% exact {agg['top_k_agreement']['exact_match']:.3f} "
            f"jaccard {agg['top_k_agreement']['jaccard']:.3f}"
        )
    print(msg)
    return 0


def cmd_allocate(a: argparse.Namespace) -> int:
    manifest = allocate_file(
        a.out,
        budget_bytes=a.budget_bytes,
        shared_dtype=a.shared_dtype,
        max_dtype=a.max_dtype,
        strict_proof=a.strict_proof,
        max_quant_mse=a.max_quant_mse,
        allocation_out=a.allocation_out,
        json_out=a.json_out,
        seed=a.seed,
    )
    drift = manifest["drift"]
    print(
        f"allocate: {a.out} total {manifest['total_bytes']} bytes / budget {manifest['budget_bytes']}; "
        f"shared {manifest['shared_dtype']}, routed histogram {manifest['dtype_histogram']}; "
        f"drift mse {drift['mse']:.6g} max_abs {drift['max_abs_err']:.6g} cosine {drift['cosine_similarity']:.6f}"
    )
    if a.json_out:
        print(f"wrote {a.json_out}")
    if a.allocation_out:
        print(f"wrote {a.allocation_out}")
    return 0


def cmd_gguf_check(a: argparse.Namespace) -> int:
    path = pathlib.Path(a.gguf)
    errors: list[str] = []
    info_report: dict[str, t.Any] = {}
    reader = GGUFReader(path)
    try:
        meta = reader.metadata
        arch = meta.get("general.architecture")
        info_report["architecture"] = arch
        info_report["tensor_count"] = len(reader.tensor_infos)
        info_report["metadata_count"] = len(meta)
        info_report["file_bytes"] = int(path.stat().st_size)
        if LAYOUT_KEY in meta and meta.get(FORMAT_KEY):
            try:
                layout = read_layout(reader)
                info_report["mode"] = "hosoforge_moe"
                info_report.update(
                    {
                        "n_layers": layout["n_layers"],
                        "n_experts": layout["n_experts"],
                        "top_k": layout["top_k"],
                        "n_embd": layout["n_embd"],
                        "expert_bytes_layout": "mixed-aware",
                    }
                )
                errors.extend(validate_moe_tensors(reader, layout))
                errors.extend(assert_qwen35moe_meta(reader, layout))
                if meta.get("general.architecture") != OUTPUT_ARCH:
                    errors.append(
                        f"general.architecture {meta.get('general.architecture')!r} != {OUTPUT_ARCH!r}"
                    )
                vision_tensors = [
                    ti.name
                    for ti in reader.tensor_infos
                    if any(
                        s in ti.name.lower()
                        for s in ("vision", "visual", "mmproj", "patch_embed")
                    )
                ]
                info_report["vision_tensors_present"] = vision_tensors
                declared_vision = meta.get("hosoforge.vision_tensors", [])
                missing_vision = [n for n in declared_vision if n not in reader]
                if missing_vision:
                    errors.append(
                        f"declared vision tensors missing: {missing_vision[:4]}"
                    )
                tokens = meta.get("tokenizer.ggml.tokens")
                if not isinstance(tokens, list) or not tokens:
                    errors.append("tokenizer.ggml.tokens missing or empty")
                else:
                    info_report["vocab_size"] = len(tokens)
                    prompt_ids = tokenize_calibration(
                        a.prompt, len(tokens), max_tokens=max(1, len(a.prompt.encode()))
                    )
                    info_report["prompt"] = a.prompt
                    info_report["prompt_token_count"] = len(prompt_ids)
                    info_report["prompt_token_ids"] = prompt_ids
            except Exception as exc:  # noqa: BLE001 - keep reporting every failed check
                errors.append(str(exc))
        else:
            info_report["mode"] = "dense_source"
            try:
                info = detect_architecture(reader)
                validate_source_tensors(reader, info)
                info_report["arch"] = info.to_dict()
            except Exception as exc:  # noqa: BLE001
                errors.append(str(exc))
    finally:
        reader.close()
    # Tokenizer and prompt check for dense files too.
    if info_report.get("mode") == "dense_source":
        with GGUFReader(path) as r:
            tokens = r.metadata.get("tokenizer.ggml.tokens")
            if isinstance(tokens, list) and tokens:
                info_report["vocab_size"] = len(tokens)
                info_report["prompt"] = a.prompt
                info_report["prompt_token_ids"] = tokenize_calibration(
                    a.prompt, len(tokens), max_tokens=64
                )
                info_report["prompt_token_count"] = len(info_report["prompt_token_ids"])
    report = {
        "format": "hosoforge.gguf_check.v1",
        "path": str(path),
        "passed": not errors,
        "errors": errors,
        "info": info_report,
    }
    _write_json(a.json_out, report)
    if errors:
        print("gguf-check: FAILED", file=sys.stderr)
        for e in errors[:20]:
            print(f"  - {e}", file=sys.stderr)
        return 1
    print(
        f"gguf-check: PASS {path} ({info_report.get('mode')}, {info_report['tensor_count']} tensors, "
        f"prompt tokens {info_report.get('prompt_token_count', 0)})"
    )
    return 0


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="hosoforge", description="Dense-to-MoE GGUF converter for HosoHoso"
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("plan", help="calibrate, partition and report a conversion plan")
    p.add_argument("--src", required=True)
    p.add_argument("--json-out", default=None)
    p.add_argument("--seed", type=int, default=0)
    _add_plan_args(p)
    p.set_defaults(func=cmd_plan)

    p = sub.add_parser(
        "convert", help="convert a dense GGUF to an exact-reconstruction MoE GGUF"
    )
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--json-out", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dtype", "--dtype", dest="output_dtype", default="auto")
    p.add_argument(
        "--shared-dtype",
        default=None,
        help="shared expert dtype (auto, F32, BF16, F16, Q8_0)",
    )
    p.add_argument("--router-dtype", default="F32")
    p.add_argument("--budget-bytes", type=int, default=None)
    p.add_argument("--max-dtype", default="BF16")
    p.add_argument("--strict-proof", action="store_true")
    p.add_argument("--max-quant-mse", type=float, default=1e-2)
    p.add_argument("--emit-lora-config", default=None)
    p.add_argument("--allocation-out", default=None)
    p.add_argument("--save-calib-stats", default=None)
    p.add_argument("--report-memory", action="store_true")
    p.add_argument("--force", action="store_true")
    _add_plan_args(p)
    p.set_defaults(func=cmd_convert)

    p = sub.add_parser(
        "prove",
        help="check exact reconstruction of a converted MoE against the dense source",
    )
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--json-out", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--tol", type=float, default=1e-6)
    p.add_argument("--rtol", type=float, default=1e-5)
    p.set_defaults(func=cmd_prove)

    p = sub.add_parser(
        "oracle", help="exhaustive top-k oracle benchmark and router comparison"
    )
    p.add_argument("--out", required=True)
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--compare", action="store_true")
    p.add_argument("--json-out", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-combinations", type=int, default=50000)
    p.set_defaults(func=cmd_oracle)

    p = sub.add_parser(
        "allocate",
        help="allocate per-expert precision under a byte budget and rewrite the GGUF",
    )
    p.add_argument("--out", required=True)
    p.add_argument("--budget-bytes", type=int, default=None)
    p.add_argument(
        "--shared-dtype", choices=("Q8_0", "BF16", "F16", "F32"), default="Q8_0"
    )
    p.add_argument("--max-dtype", default="BF16")
    p.add_argument("--strict-proof", action="store_true")
    p.add_argument("--max-quant-mse", type=float, default=1e-2)
    p.add_argument("--allocation-out", default=None)
    p.add_argument("--json-out", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_allocate)

    p = sub.add_parser(
        "gguf-check",
        help="validate GGUF metadata, tensor names/shapes/alignments and prompt encoding",
    )
    p.add_argument("--gguf", required=True)
    p.add_argument("--prompt", default="hello")
    p.add_argument("--json-out", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_gguf_check)
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = _build_parser()
    args = ap.parse_args(argv)
    try:
        return int(args.func(args))
    except (
        ArchitectureError,
        GGUFError,
        PartitionError,
        RouterError,
        UtilizationError,
        AllocationError,
        ProofError,
        OracleError,
        FileExistsError,
        FileNotFoundError,
        ValueError,
    ) as exc:
        print(f"hosoforge: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
