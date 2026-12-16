#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hix2 project
"""Capture rotated input Hessians for HI4 language-model linears.

This is a calibration-only helper for the Zig HI4 quantizer. It runs the
instruction-tuned HF text model on the existing calibration corpus, hooks
every eligible language-model ``nn.Linear``, rotates each captured input row
with the exact HIX2-KIR ``rot1dSeed`` transform (FWHT-128 + column signs,
seed 0x12345678, col_off 0), and accumulates ``H_rot = sum_t x_rot x_rot^T``
in float32. One raw little-endian f32 ``[K, K]`` file is written per tensor as

    <tensor_name>.hi4_hessian.f32

where ``tensor_name`` is the HF state-dict name (for example
``model.language_model.layers.0.self_attn.q_proj.weight``). The manifest
records the corpus/model/rotation provenance and per-file SHA-256.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.dynamic_module_utils import get_class_from_dynamic_module

# Must match src/quantizer/kir_compute.zig and src/quantizer/port/hi4.zig.
ROT_WIDTH = 128
ROT_SEED = 0x12345678
ROT_COL_OFF = 0
ROT_HASH_MUL = 2654435761
HESSIAN_SUFFIX = ".hi4_hessian.f32"
LM_PREFIX = "model.language_model."

_SIGN_CACHE: dict[tuple[int, torch.device], torch.Tensor] = {}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rotation_signs(num_cols: int, device: torch.device) -> torch.Tensor:
    """Exact ``kir_compute.colSign`` for every column, shaped [1, blocks, 128]."""
    key = (num_cols, device)
    cached = _SIGN_CACHE.get(key)
    if cached is not None:
        return cached
    if num_cols % ROT_WIDTH != 0:
        raise ValueError(f"rotation width mismatch: cols={num_cols} not % {ROT_WIDTH}")
    vals = []
    for col in range(num_cols):
        idx = (ROT_COL_OFF + col) & 0xFFFFFFFF
        h = ((ROT_SEED ^ idx) * ROT_HASH_MUL) & 0xFFFFFFFF
        vals.append(-1.0 if (h & 0x80000000) else 1.0)
    signs = torch.tensor(vals, dtype=torch.float64, device=device).reshape(
        1, num_cols // ROT_WIDTH, ROT_WIDTH
    )
    _SIGN_CACHE[key] = signs
    return signs


def rotate_hi4_f32(x: torch.Tensor) -> torch.Tensor:
    """Apply ``kir.rot1dSeed(row, 0, 0x12345678)`` blockwise to [N, K] f32."""
    if x.ndim != 2:
        raise ValueError(f"expected [N, K], got {tuple(x.shape)}")
    n, k = x.shape
    if k % ROT_WIDTH != 0:
        raise ValueError(f"K={k} is not a multiple of {ROT_WIDTH}")
    blocks = k // ROT_WIDTH
    y = x.to(torch.float64).reshape(n, blocks, ROT_WIDTH)
    y = y * rotation_signs(k, x.device)
    step = 1
    while step < ROT_WIDTH:
        groups = ROT_WIDTH // (2 * step)
        yv = y.reshape(n, blocks, groups, 2, step)
        a = yv[:, :, :, 0, :].clone()
        b = yv[:, :, :, 1, :].clone()
        yv[:, :, :, 0, :] = a + b
        yv[:, :, :, 1, :] = a - b
        y = yv.reshape(n, blocks, ROT_WIDTH)
        step *= 2
    y = y * (1.0 / math.sqrt(ROT_WIDTH))
    return y.reshape(n, k).to(torch.float32)


def is_eligible_hi4_weight(name: str, shape: tuple[int, ...], dtype: torch.dtype) -> bool:
    """Mirror tools/quantizer/main.zig + hi4.isEligibleHi4Tensor for lm weights."""
    if not name.endswith(".weight") or len(shape) != 2:
        return False
    if dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    if "embed_tokens" in name or "lm_head" in name or "norm" in name:
        return False
    hard_exclude = (
        "norm",
        "router",
        "indexer",
        "conv1d",
        "hyper_connection",
        "shared_expert_gate",
        "engram_layer.multi_head_embedding",
        "hc_head",
        "hc_attn_layer",
        "hc_mlp_layer",
        "attn_hc",
        "ffn_hc",
        ".mlp.gate",
        ".in_proj_a",
        ".in_proj_b",
        ".ple.key_proj",
        ".ple.value_proj",
        ".ple.conv1d",
        "ngram_embedding.shard_",
        ".bias",
    )
    if any(needle in name for needle in hard_exclude):
        return False
    for word in ("visual", "mtp", "vit", "vision_tower", "dfly_layers"):
        if f".{word}." in name or name.endswith(f".{word}"):
            return False
    rows, cols = int(shape[0]), int(shape[1])
    return rows > 0 and cols > 0 and rows % 16 == 0 and cols % ROT_WIDTH == 0


def load_language_model(model_dir: Path, device: torch.device):
    cfg = AutoConfig.from_pretrained(
        str(model_dir), trust_remote_code=True, local_files_only=True
    )
    text_cfg = cfg.text_config
    lm_cls = get_class_from_dynamic_module(
        "modeling_lfm3.Lfm3Model", str(model_dir), local_files_only=True
    )
    lm = lm_cls(text_cfg).to(dtype=torch.bfloat16)

    st_path = model_dir / "model.safetensors"
    if not st_path.is_file():
        raise FileNotFoundError(f"expected single-file snapshot at {st_path}")
    lm_sd: dict[str, torch.Tensor] = {}
    weight_shapes: dict[str, tuple[int, ...]] = {}
    weight_dtypes: dict[str, torch.dtype] = {}
    with safe_open(str(st_path), framework="pt", device="cpu") as sf:
        for key in sf.keys():
            if not key.startswith(LM_PREFIX):
                continue
            tensor = sf.get_tensor(key)
            local_key = key[len(LM_PREFIX) :]
            lm_sd[local_key] = tensor
            if key.endswith(".weight"):
                weight_shapes[key] = tuple(int(v) for v in tensor.shape)
                weight_dtypes[key] = tensor.dtype
    lm.load_state_dict(lm_sd, strict=True)
    del lm_sd
    lm = lm.to(device=device).eval()
    return lm, weight_shapes, weight_dtypes


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="local HF LFM3-Omni snapshot dir")
    ap.add_argument("--corpus", required=True, help="calibration text file")
    ap.add_argument("--out-dir", required=True, help="directory for *.hi4_hessian.f32")
    ap.add_argument("--manifest", required=True, help="manifest JSON path")
    ap.add_argument("--tokens", type=int, default=131072, help="calibration tokens (default 131072)")
    ap.add_argument("--seq-len", type=int, default=512, help="tokens per forward chunk")
    ap.add_argument("--device", default="cuda:0", help="torch device, default cuda:0")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if args.tokens <= 0 or args.seq_len <= 0:
        raise SystemExit("--tokens and --seq-len must be positive")
    if args.seq_len % 2 != 0:
        raise SystemExit("--seq-len must be even")
    if not (0 <= ROT_COL_OFF < ROT_WIDTH):
        raise SystemExit("invalid fixed col_off")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA/HIP device requested but torch.cuda.is_available() is false")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    model_dir = Path(args.model).resolve()
    corpus_path = Path(args.corpus).resolve()
    out_dir = Path(args.out_dir).resolve()
    manifest_path = Path(args.manifest).resolve()
    if not model_dir.is_dir():
        raise SystemExit(f"model snapshot not found: {model_dir}")
    if not corpus_path.is_file():
        raise SystemExit(f"calibration corpus not found: {corpus_path}")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    stale = [p for p in out_dir.iterdir() if p.is_file() or p.is_symlink()]
    if stale:
        raise SystemExit(f"output dir must be empty (found {stale[0].name}): {out_dir}")

    t0 = time.time()
    print(f"[calib] loading tokenizer from {model_dir}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir), trust_remote_code=True, local_files_only=True
    )
    text = corpus_path.read_text(encoding="utf-8")
    token_ids = tokenizer(text, add_special_tokens=False).input_ids
    total_available = len(token_ids)
    if total_available < args.tokens:
        raise SystemExit(
            f"corpus has {total_available} tokens, fewer than requested {args.tokens}"
        )
    token_ids = token_ids[: args.tokens]
    print(
        f"[calib] corpora={corpus_path.name} tokens_available={total_available} "
        f"tokens_used={len(token_ids)} tokenizer_vocab={tokenizer.vocab_size}",
        flush=True,
    )

    print(f"[calib] loading LFM3 text backbone to {device}", flush=True)
    lm, weight_shapes, weight_dtypes = load_language_model(model_dir, device)
    props = torch.cuda.get_device_properties(device) if device.type == "cuda" else None
    if props is not None:
        print(
            f"[calib] gpu={props.name} arch={getattr(props, 'gcnArchName', 'unknown')} "
            f"mem_GiB={props.total_memory / 2**30:.2f}",
            flush=True,
        )

    eligible: dict[str, tuple[int, int]] = {}
    for key, shape in weight_shapes.items():
        if is_eligible_hi4_weight(key, shape, weight_dtypes[key]):
            eligible[key] = (shape[0], shape[1])

    linear_modules: dict[str, tuple[int, int]] = {}
    for mod_name, mod in lm.named_modules():
        if isinstance(mod, torch.nn.Linear):
            tensor_name = LM_PREFIX + mod_name + ".weight"
            linear_modules[tensor_name] = (int(mod.weight.shape[0]), int(mod.weight.shape[1]))
    if eligible != linear_modules:
        missing_mod = sorted(set(eligible) - set(linear_modules))
        extra_mod = sorted(set(linear_modules) - set(eligible))
        raise SystemExit(
            "eligible module mismatch: missing_in_model="
            f"{missing_mod[:5]} extra_linears={extra_mod[:5]} "
            f"eligible={len(eligible)} linears={len(linear_modules)}"
        )
    if not eligible:
        raise SystemExit("no eligible HI4 linears found")
    if len(eligible) != 153:
        print(f"[calib] note: eligible_count={len(eligible)} (LFM3-Omni expects 153)", flush=True)

    hessians: dict[str, torch.Tensor] = {}
    tokens_by_tensor: dict[str, int] = {}
    handles = []
    for tensor_name in sorted(eligible):
        rows, cols = eligible[tensor_name]
        hessians[tensor_name] = torch.zeros(
            (cols, cols), dtype=torch.float32, device=device
        )
        tokens_by_tensor[tensor_name] = 0

    def make_hook(tensor_name: str, expected_cols: int):
        def hook(module, inputs):
            del module
            x = inputs[0]
            if x.shape[-1] != expected_cols:
                raise RuntimeError(
                    f"{tensor_name}: expected input dim {expected_cols}, got {tuple(x.shape)}"
                )
            flat = x.detach().reshape(-1, x.shape[-1])
            xr = rotate_hi4_f32(flat)
            hessians[tensor_name].addmm_(xr.t(), xr)
            tokens_by_tensor[tensor_name] += int(xr.shape[0])

        return hook

    for tensor_name in sorted(eligible):
        rows, cols = eligible[tensor_name]
        mod_name = tensor_name[len(LM_PREFIX) : -len(".weight")]
        module = lm.get_submodule(mod_name)
        handles.append(module.register_forward_pre_hook(make_hook(tensor_name, cols)))

    n_batches = (len(token_ids) + args.seq_len - 1) // args.seq_len
    log_every = max(1, n_batches // 20)
    seen = 0
    print(
        f"[calib] accumulating {len(eligible)} Hessians: tokens={len(token_ids)} "
        f"seq_len={args.seq_len} batches={n_batches}",
        flush=True,
    )
    t_fwd = time.time()
    try:
        with torch.no_grad():
            for bi in range(n_batches):
                start = bi * args.seq_len
                chunk = token_ids[start : start + args.seq_len]
                ids = torch.tensor(chunk, dtype=torch.long, device=device).unsqueeze(0)
                out = lm(input_ids=ids, use_cache=False)
                if not torch.isfinite(out.last_hidden_state).all():
                    raise RuntimeError(f"non-finite language-model output in batch {bi}")
                seen += len(chunk)
                if (bi + 1) % log_every == 0 or bi + 1 == n_batches:
                    elapsed = time.time() - t_fwd
                    print(
                        f"[calib] batch {bi + 1}/{n_batches} tokens={seen} "
                        f"rate={seen / max(elapsed, 1e-9):.1f} tok/s",
                        flush=True,
                    )
    finally:
        for handle in handles:
            handle.remove()

    if seen != len(token_ids):
        raise RuntimeError(f"tokens seen {seen} != requested {len(token_ids)}")
    wrong_counts = {
        name: count for name, count in tokens_by_tensor.items() if count != seen
    }
    if wrong_counts:
        first = next(iter(wrong_counts.items()))
        raise RuntimeError(f"calibration token count mismatch for {first[0]}: {first[1]} != {seen}")
    for tensor_name, h in hessians.items():
        if not torch.isfinite(h).all():
            raise RuntimeError(f"non-finite Hessian accumulated for {tensor_name}")

    t_write = time.time()
    entries = []
    total_bytes = 0
    for idx, tensor_name in enumerate(sorted(eligible), 1):
        rows, cols = eligible[tensor_name]
        h = hessians[tensor_name]
        h_sym = 0.5 * (h + h.t())
        diag = torch.diagonal(h_sym)
        if not torch.isfinite(h_sym).all() or not bool((diag > 0).all()):
            raise RuntimeError(f"invalid Hessian for {tensor_name}")
        arr = h_sym.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
        arr = arr.astype("<f4", copy=False)
        filename = tensor_name + HESSIAN_SUFFIX
        path = out_dir / filename
        digest = hashlib.sha256()
        view = memoryview(arr).cast("B")
        with path.open("wb") as fh:
            for off in range(0, len(view), 64 * 1024 * 1024):
                piece = view[off : off + 64 * 1024 * 1024]
                fh.write(piece)
                digest.update(piece)
        expected_bytes = cols * cols * 4
        if path.stat().st_size != expected_bytes:
            raise RuntimeError(f"short write for {path}")
        total_bytes += expected_bytes
        diag_mean = float(diag.mean().item())
        diag_min = float(diag.min().item())
        diag_max = float(diag.max().item())
        entries.append(
            {
                "tensor": tensor_name,
                "file": filename,
                "rows": rows,
                "cols": cols,
                "bytes": expected_bytes,
                "sha256": digest.hexdigest(),
                "tokens": tokens_by_tensor[tensor_name],
                "diag_mean": diag_mean,
                "diag_min": diag_min,
                "diag_max": diag_max,
            }
        )
        del h_sym, arr
        if idx % 16 == 0 or idx == len(eligible):
            print(
                f"[calib] wrote {idx}/{len(eligible)} Hessians bytes={total_bytes} "
                f"last={tensor_name}",
                flush=True,
            )

    config_path = model_dir / "config.json"
    model_st_path = model_dir / "model.safetensors"
    script_path = Path(__file__).resolve()
    manifest = {
        "schema": "hi4-hessian-manifest-v1",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "helper": {
            "path": str(script_path),
            "sha256": sha256_file(script_path),
        },
        "model": {
            "snapshot": str(model_dir),
            "revision": model_dir.name,
            "config_sha256": sha256_file(config_path),
            "model_safetensors": str(model_st_path),
            "model_safetensors_bytes": model_st_path.stat().st_size,
            "model_safetensors_sha256": sha256_file(model_st_path),
            "text_model_type": str(lm.config.model_type),
            "hidden_size": int(lm.config.hidden_size),
            "num_hidden_layers": int(lm.config.num_hidden_layers),
            "vocab_size": int(lm.config.vocab_size),
        },
        "tokenizer": {
            "class": type(tokenizer).__name__,
            "vocab_size": int(tokenizer.vocab_size),
            "path": str(model_dir),
        },
        "corpus": {
            "path": str(corpus_path),
            "sha256": sha256_file(corpus_path),
            "tokens_available": total_available,
            "tokens_used": len(token_ids),
            "add_special_tokens": False,
        },
        "calibration": {
            "seq_len": args.seq_len,
            "batches": n_batches,
            "tokens_seen": seen,
            "activation_dtype": "bfloat16",
            "forward_dtype": "bfloat16",
            "model_weights_dtype": "bfloat16",
            "torch_version": torch.__version__,
            "torch_hip": getattr(torch.version, "hip", None),
            "device": str(device),
            "gpu_name": props.name if props is not None else None,
            "gpu_arch": getattr(props, "gcnArchName", None) if props is not None else None,
            "elapsed_forward_s": round(time.time() - t_fwd, 3),
            "elapsed_write_s": round(time.time() - t_write, 3),
            "elapsed_total_s": round(time.time() - t0, 3),
        },
        "rotation": {
            "name": "hi4_rot1d",
            "basis": "rotated",
            "transform": "blockwise column signs then normalized FWHT-128; H_rot = sum_t x_rot x_rot^T",
            "width": ROT_WIDTH,
            "seed": f"0x{ROT_SEED:08x}",
            "seed_int": ROT_SEED,
            "col_off": ROT_COL_OFF,
            "sign_hash_mul": ROT_HASH_MUL,
            "normalization": "1/sqrt(128)",
            "compute_dtype": "float64",
            "input_source": "cast of captured BF16 linear input to float32",
            "accumulation_dtype": "float32",
        },
        "hessian": {
            "format": "raw row-major little-endian float32 [cols, cols], symmetric",
            "filename_mapping": "<tensor_name>.hi4_hessian.f32",
            "suffix": HESSIAN_SUFFIX,
            "tensor_count": len(entries),
            "total_bytes": total_bytes,
            "uncalibrated_eligible_tensors": [],
        },
        "tensors": entries,
    }
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=False)
        fh.write("\n")
    print(
        f"[calib] done: tensors={len(entries)} bytes={total_bytes} "
        f"out_dir={out_dir} manifest={manifest_path} elapsed={time.time() - t0:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
