#!/usr/bin/env python3
"""Train & distill a compact LFM3-Omni-2B / LFM3-1.7B Spotlight sidecar head.

Produces `spotlight_head.safetensors` for `hix2` (`POST /v1/spotlight`):
  - Per-(global layer, head) learned temperature & relevance weights `[6, 16]`
    over LFM3's 6 global full-attention layers `[2, 6, 10, 14, 18, 22]`.
  - Optional compact 2-layer SiLU MLP over pooled `[probe -> item]` per-head
    attention statistics (`mean`, `max`, `sum`, `log1p(100 * sum)` -> 384 dims),
    outputting calibrated probabilities in `[0.0, 1.0]`.
  - Optional lightweight LoRA adapters on `q_proj` / `k_proj` of the 6 global
    full-attention layers only (with optional merge-and-save export).

Supports:
  - PyTorch `mps` (Apple Silicon M4 Pro / M5U), `cuda` (ROCm HIP / CUDA), and `cpu`.
  - Free SWE git-diff supervision (`--from-git-repo`) & SWE-bench/SWE-smith patches.
  - Option A teacher distillation (`--distill-jsonl` or live `--option-a-url`).
  - Synthetic dry-run (`--dry-run`) for CI / offline verification.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import random
import re
import struct
import subprocess
import sys
import time
from typing import Any, Iterable, Sequence
import urllib.request

import torch
import torch.nn as nn
import torch.nn.functional as F

GLOBAL_ATTN_LAYERS: tuple[int, ...] = (2, 6, 10, 14, 18, 22)
N_GLOBAL_LAYERS: int = len(GLOBAL_ATTN_LAYERS)
N_Q_HEADS: int = 16
TOTAL_HEADS: int = N_GLOBAL_LAYERS * N_Q_HEADS  # 96
HEAD_DIM: int = 128


@dataclass
class SpotlightExample:
    """One training/distillation example (`context items + query -> labels`)."""

    query: str
    items: list[str]
    hard_labels: list[float]
    soft_scores: list[float] | None = None
    source_id: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Device & dtype helpers (ROCm/CUDA, Apple Silicon MPS, CPU)
# ---------------------------------------------------------------------------


def resolve_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_backbone_dtype(device: torch.device, requested: str = "auto") -> torch.dtype:
    if requested == "fp32" or requested == "float32":
        return torch.float32
    if requested == "fp16" or requested == "float16":
        return torch.float16
    if requested == "bf16" or requested == "bfloat16":
        return torch.bfloat16
    if device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    if device.type == "mps":
        # fp16 is universally supported and fast across Apple Silicon MPS ops
        return torch.float16
    return torch.float32


# ---------------------------------------------------------------------------
# Pure-Python safetensors writer/reader fallback (matches hix2 SpotlightHead)
# ---------------------------------------------------------------------------


def save_safetensors_f32(
    path: str | Path,
    tensors: dict[str, torch.Tensor],
    metadata: dict[str, str] | None = None,
) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_tensors = {k: v.detach().to(device="cpu", dtype=torch.float32).contiguous() for k, v in tensors.items()}

    try:
        from safetensors.torch import save_file  # type: ignore

        save_file(cpu_tensors, str(out_path), metadata=metadata)
        return out_path
    except ImportError:
        pass

    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    offset = 0
    chunks: list[bytes] = []
    for name in sorted(cpu_tensors.keys()):
        t = cpu_tensors[name]
        raw = t.numpy().tobytes() if hasattr(t, "numpy") else bytes(bytearray(t.untyped_storage()))
        nbytes = len(raw)
        header[name] = {
            "dtype": "F32",
            "shape": list(t.shape),
            "data_offsets": [offset, offset + nbytes],
        }
        chunks.append(raw)
        offset += nbytes

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) & 7
    if pad:
        hdr_bytes += b" " * pad
    with out_path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)
    return out_path


def load_safetensors_f32(path: str | Path) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    p = Path(path)
    data = p.read_bytes()
    if len(data) < 8:
        raise ValueError(f"Truncated safetensors file: {p}")
    hdr_len = struct.unpack_from("<Q", data, 0)[0]
    hdr = json.loads(data[8 : 8 + hdr_len].decode("utf-8"))
    meta = hdr.pop("__metadata__", {})
    payload = memoryview(data)[8 + hdr_len :]
    out: dict[str, torch.Tensor] = {}
    for name, info in hdr.items():
        if info["dtype"] != "F32":
            raise ValueError(f"Expected F32 for {name}, got {info['dtype']}")
        s, e = info["data_offsets"]
        raw = bytes(payload[s:e])
        t = torch.frombuffer(bytearray(raw), dtype=torch.float32).clone().reshape(info["shape"])
        out[name] = t
    return out, meta


# ---------------------------------------------------------------------------
# SpotlightHead PyTorch module (1:1 mathematical match with hix2 Zig scorer)
# ---------------------------------------------------------------------------


def pool_item_attention_features(
    attn_mass: torch.Tensor,  # [total_heads, ctx_len]
    item_token_weights: Sequence[Sequence[tuple[int, float]]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pools `[mean, max, sum, log1p(100*sum)]` per item from `[96, ctx_len]` attention mass.

    `item_token_weights[i]` is a sequence of `(ctx_tok_idx, normalized_weight)` pairs
    matching `hix2`'s `LineSpanMap`.
    Returns `(feat_mean, feat_max, feat_sum, feat_log_sum)`, each `[num_items, total_heads]`.
    """
    n_heads, ctx_len = attn_mass.shape
    num_items = len(item_token_weights)
    device = attn_mass.device
    dtype = attn_mass.dtype

    flat_li: list[int] = []
    flat_tok: list[int] = []
    flat_w: list[float] = []
    for li, pairs in enumerate(item_token_weights):
        for t, w in pairs:
            if 0 <= t < ctx_len:
                flat_li.append(li)
                flat_tok.append(t)
                flat_w.append(float(w))

    f_sum = torch.zeros((num_items, n_heads), device=device, dtype=dtype)
    if not flat_li:
        return f_sum, f_sum.clone(), f_sum.clone(), f_sum.clone()

    li_t = torch.tensor(flat_li, device=device, dtype=torch.long)
    tok_t = torch.tensor(flat_tok, device=device, dtype=torch.long)
    w_t = torch.tensor(flat_w, device=device, dtype=dtype)

    vals = attn_mass.transpose(0, 1).index_select(0, tok_t)  # [nnz, n_heads]
    f_sum.index_add_(0, li_t, vals * w_t.unsqueeze(1))

    w_sum = torch.zeros((num_items, 1), device=device, dtype=dtype)
    w_sum.index_add_(0, li_t, w_t.unsqueeze(1))
    f_mean = f_sum / w_sum.clamp_min(1e-6)

    f_max = torch.zeros((num_items, n_heads), device=device, dtype=dtype)
    f_max.scatter_reduce_(0, li_t.unsqueeze(1).expand(-1, n_heads), vals, reduce="amax", include_self=True)

    f_log_sum = torch.log1p(100.0 * f_sum.clamp_min(0.0))
    return f_mean, f_max, f_sum, f_log_sum


class SpotlightHeadModule(nn.Module):
    """Compact sidecar head matching `src/model/lfm3/spotlight_head.zig`."""

    def __init__(
        self,
        n_global_layers: int = N_GLOBAL_LAYERS,
        n_q_heads: int = N_Q_HEADS,
        mlp_hidden: int = 64,
        init_temp: float = 1.0,
    ) -> None:
        super().__init__()
        self.n_global_layers = n_global_layers
        self.n_q_heads = n_q_heads
        self.total_heads = n_global_layers * n_q_heads
        self.mlp_hidden = mlp_hidden

        self.head_weights = nn.Parameter(torch.full((n_global_layers, n_q_heads), 1.0 / self.total_heads))
        self.head_log_temps = nn.Parameter(torch.full((n_global_layers, n_q_heads), math.log(max(init_temp, 1e-3))))
        self.logit_scale = nn.Parameter(torch.tensor([1.0]))
        self.logit_bias = nn.Parameter(torch.tensor([0.0]))

        if mlp_hidden > 0:
            self.mlp_in_dim = 4 * self.total_heads
            self.mlp_w1 = nn.Parameter(torch.empty((mlp_hidden, self.mlp_in_dim)))
            self.mlp_b1 = nn.Parameter(torch.zeros((mlp_hidden,)))
            self.mlp_w2 = nn.Parameter(torch.zeros((1, mlp_hidden)))
            self.mlp_b2 = nn.Parameter(torch.zeros((1,)))
            nn.init.kaiming_uniform_(self.mlp_w1, a=math.sqrt(5))
            # Start near linear-head solution so training is stable from step 0
            nn.init.normal_(self.mlp_w2, mean=0.0, std=1e-2)
        else:
            self.mlp_in_dim = 0

    def head_temps(self) -> torch.Tensor:
        return torch.exp(self.head_log_temps).clamp(0.05, 20.0)

    def head_inv_temps(self) -> torch.Tensor:
        return 1.0 / self.head_temps()

    def forward_from_pooled(
        self,
        f_mean: torch.Tensor,
        f_max: torch.Tensor,
        f_sum: torch.Tensor,
        f_log_sum: torch.Tensor,
    ) -> torch.Tensor:
        """Returns raw logits `[num_items]` before sigmoid."""
        hw_flat = self.head_weights.reshape(-1)
        lin = (f_sum * hw_flat.unsqueeze(0)).sum(dim=-1)
        logits = self.logit_scale[0] * lin + self.logit_bias[0]
        if self.mlp_hidden > 0:
            feats = torch.cat([f_mean, f_max, f_sum, f_log_sum], dim=-1)  # [N, 4*H]
            h = F.silu(F.linear(feats, self.mlp_w1, self.mlp_b1))
            mlp_out = F.linear(h, self.mlp_w2, self.mlp_b2).squeeze(-1)
            logits = logits + mlp_out
        return logits

    def export_tensors(self) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {
            "head_weights": self.head_weights.detach(),
            "head_temps": self.head_temps().detach(),
            "logit_scale": self.logit_scale.detach(),
            "logit_bias": self.logit_bias.detach(),
        }
        if self.mlp_hidden > 0:
            out["mlp_w1"] = self.mlp_w1.detach()
            out["mlp_b1"] = self.mlp_b1.detach()
            out["mlp_w2"] = self.mlp_w2.detach()
            out["mlp_b2"] = self.mlp_b2.detach()
        return out

    def save_safetensors(self, path: str | Path) -> Path:
        meta = {
            "format": "hix2.spotlight_head.v1",
            "arch": "lfm3",
            "n_global_layers": str(self.n_global_layers),
            "n_q_heads": str(self.n_q_heads),
            "feature_mode": "mean_max_sum_log" if self.mlp_hidden > 0 else "linear_sum",
        }
        return save_safetensors_f32(path, self.export_tensors(), metadata=meta)


# ---------------------------------------------------------------------------
# Lightweight LoRA on Q/K projections of the 6 global attention layers only
# ---------------------------------------------------------------------------


class GlobalQKLoRALinear(nn.Module):
    """Wraps a frozen `nn.Linear` with a trainable rank-`r` LoRA delta."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = rank
        self.scaling = alpha / max(1, rank)
        in_f = base.in_features
        out_f = base.out_features
        dev = base.weight.device
        dt = torch.float32
        self.lora_a = nn.Parameter(torch.empty((rank, in_f), device=dev, dtype=dt))
        self.lora_b = nn.Parameter(torch.zeros((out_f, rank), device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_a), self.lora_b) * self.scaling
        return out + delta.to(dtype=out.dtype)

    @torch.no_grad()
    def merged_weight(self) -> torch.Tensor:
        delta = (self.lora_b @ self.lora_a) * self.scaling
        return (self.base.weight.float() + delta).to(dtype=self.base.weight.dtype)


def attach_global_qk_lora(
    backbone_layers: nn.ModuleList,
    global_layer_indices: Sequence[int] = GLOBAL_ATTN_LAYERS,
    rank: int = 8,
    alpha: float = 16.0,
) -> list[tuple[int, str, GlobalQKLoRALinear]]:
    """Attaches trainable LoRA ONLY on `q_proj` and `k_proj` of the 6 global attention layers."""
    if rank <= 0:
        return []
    attached: list[tuple[int, str, GlobalQKLoRALinear]] = []
    for li in global_layer_indices:
        layer = backbone_layers[li]
        attn = getattr(layer, "self_attn", None)
        if attn is None:
            continue
        for proj_name in ("q_proj", "k_proj"):
            mod = getattr(attn, proj_name, None)
            if isinstance(mod, nn.Linear):
                wrapped = GlobalQKLoRALinear(mod, rank=rank, alpha=alpha)
                setattr(attn, proj_name, wrapped)
                attached.append((li, proj_name, wrapped))
    return attached


# ---------------------------------------------------------------------------
# Composite loss: alpha * BCE_hard + (1 - alpha) * BCE_soft + beta * listwise
# ---------------------------------------------------------------------------


def compute_spotlight_loss(
    logits: torch.Tensor,
    hard_labels: torch.Tensor,
    soft_scores: torch.Tensor | None = None,
    *,
    alpha: float = 0.5,
    beta_rank: float = 0.25,
    rank_temp: float = 0.5,
    pos_weight_cap: float = 8.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Composite hard + soft distillation + listwise ranking loss."""
    n_pos = hard_labels.sum().clamp_min(1.0)
    n_neg = (hard_labels.numel() - hard_labels.sum()).clamp_min(1.0)
    pw = (n_neg / n_pos).clamp(1.0, pos_weight_cap)
    bce_hard = F.binary_cross_entropy_with_logits(logits, hard_labels, pos_weight=pw)

    if soft_scores is not None:
        soft_clamped = soft_scores.clamp(1e-5, 1.0 - 1e-5)
        soft_item_w = 1.0 + (pw - 1.0) * soft_clamped
        bce_soft = (F.binary_cross_entropy_with_logits(logits, soft_clamped, reduction="none") * soft_item_w).mean()
        eff_alpha = alpha
        target_for_rank = alpha * hard_labels + (1.0 - alpha) * soft_scores
    else:
        bce_soft = torch.zeros((), device=logits.device, dtype=logits.dtype)
        eff_alpha = 1.0
        target_for_rank = hard_labels

    # Listwise ranking loss (sharpened ListNet KL so small soft-label floors on negatives don't cap margin)
    if logits.numel() >= 2 and (target_for_rank.max() - target_for_rank.min()) > 1e-4:
        p_target = F.softmax(target_for_rank / 0.15, dim=0)
        log_p_pred = F.log_softmax(logits / rank_temp, dim=0)
        rank_loss = -(p_target * log_p_pred).sum() - (-(p_target * (p_target + 1e-8).log()).sum())
        rank_loss = rank_loss.clamp_min(0.0)
    else:
        rank_loss = torch.zeros((), device=logits.device, dtype=logits.dtype)

    total = eff_alpha * bce_hard + (1.0 - eff_alpha) * bce_soft + beta_rank * rank_loss
    metrics = {
        "loss": float(total.detach()),
        "bce_hard": float(bce_hard.detach()),
        "bce_soft": float(bce_soft.detach()),
        "rank_loss": float(rank_loss.detach()),
    }
    return total, metrics


# ---------------------------------------------------------------------------
# Free SWE git-diff & SWE-bench / SWE-smith dataset builders
# ---------------------------------------------------------------------------

_HUNK_HDR_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")


def parse_unified_diff_to_items(
    diff_text: str,
    query: str,
    *,
    max_items: int = 256,
    graded_neighbor_score: float = 0.0,
    source_id: str = "",
) -> list[SpotlightExample]:
    """Converts a unified git diff / SWE patch into line-level `SpotlightExample`s.

    Touched lines (`-` / modified pre-image lines or `+` anchor context) are labeled `1.0`
    while unchanged context lines in the file hunks are labeled `0.0` (or `graded_neighbor_score`
    for immediately adjacent lines when `graded_neighbor_score > 0`).
    """
    files: list[tuple[str, list[tuple[str, float]]]] = []
    cur_file: str | None = None
    cur_lines: list[tuple[str, float]] = []
    in_hunk = False

    for raw_line in diff_text.splitlines():
        if raw_line.startswith("diff --git "):
            if cur_file and cur_lines:
                files.append((cur_file, cur_lines))
            cur_file = raw_line.split(" b/")[-1].strip()
            cur_lines = []
            in_hunk = False
            continue
        if raw_line.startswith("--- ") or raw_line.startswith("+++ "):
            if raw_line.startswith("+++ b/"):
                cur_file = raw_line[6:].strip()
            elif cur_file is None and raw_line.startswith("--- a/"):
                cur_file = raw_line[6:].strip()
            continue
        m = _HUNK_HDR_RE.match(raw_line)
        if m:
            in_hunk = True
            hdr_ctx = m.group(5).strip()
            if hdr_ctx:
                cur_lines.append((f"// {cur_file or 'file'}: {hdr_ctx}", 0.25 if graded_neighbor_score > 0 else 0.0))
            continue
        if not in_hunk:
            continue
        if raw_line.startswith("-") and not raw_line.startswith("---"):
            cur_lines.append((f"{cur_file or 'file'} | {raw_line[1:]}", 1.0))
        elif raw_line.startswith(" "):
            cur_lines.append((f"{cur_file or 'file'} | {raw_line[1:]}", 0.0))
        elif raw_line.startswith("+") and not raw_line.startswith("+++"):
            # Mark preceding/anchor position as relevant if no '-' line preceded it
            if cur_lines and cur_lines[-1][1] == 0.0:
                txt, _ = cur_lines[-1]
                cur_lines[-1] = (txt, 1.0)
        if len(cur_lines) >= max_items:
            in_hunk = False

    if cur_file and cur_lines:
        files.append((cur_file, cur_lines))

    # Build a combined example across touched files up to `max_items`
    items: list[str] = []
    labels: list[float] = []
    for fname, lines in files:
        if len(items) >= max_items:
            break
        items.append(f"# File: {fname}")
        labels.append(0.0)
        for text, lbl in lines:
            if len(items) >= max_items:
                break
            items.append(text)
            labels.append(lbl)

    if graded_neighbor_score > 0.0 and len(labels) >= 2:
        for i, lbl in enumerate(list(labels)):
            if lbl >= 0.9:
                if i > 0 and labels[i - 1] == 0.0:
                    labels[i - 1] = graded_neighbor_score
                if i + 1 < len(labels) and labels[i + 1] == 0.0:
                    labels[i + 1] = graded_neighbor_score

    if not items or sum(1 for x in labels if x >= 0.5) == 0:
        return []
    return [SpotlightExample(query=query, items=items, hard_labels=labels, source_id=source_id)]


def extract_swe_examples_from_git(
    repo_path: str | Path,
    max_commits: int = 50,
    *,
    max_items: int = 256,
    context_lines: int = 12,
    graded_neighbor_score: float = 0.0,
    min_neg: int = 4,
    max_pos_frac: float = 0.65,
    add_distractors: bool = False,
    seed: int = 42,
) -> list[SpotlightExample]:
    """Extracts free SWE git-diff supervision examples from local git commits."""
    cmd = [
        "git",
        "-C",
        str(repo_path),
        "log",
        f"-n{max_commits}",
        "--no-merges",
        f"-U{context_lines}",
        "--format=__HIX2_COMMIT__%H%x00%s%n%b__HIX2_DIFF__",
        "-p",
        "--",
        ".",
        ":!*.lock",
        ":!*.png",
        ":!*.jpg",
        ":!*.jpeg",
        ":!*.svg",
        ":!*.safetensors",
        ":!*.bin",
        ":!*.min.js",
        ":!*.json",
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    repo_tag = Path(repo_path).name
    raw_examples: list[SpotlightExample] = []
    neg_blocks: list[tuple[str, list[str]]] = []
    for chunk in proc.stdout.split("__HIX2_COMMIT__"):
        if "__HIX2_DIFF__" not in chunk:
            continue
        hdr, diff = chunk.split("__HIX2_DIFF__", 1)
        if "\x00" not in hdr:
            continue
        sha, msg = hdr.split("\x00", 1)
        query = " ".join(msg.strip().split())
        if len(query) < 8 or not diff.strip():
            continue
        parsed = parse_unified_diff_to_items(
            diff,
            query=query,
            max_items=max_items,
            graded_neighbor_score=graded_neighbor_score,
            source_id=f"{repo_tag}:{sha[:12]}",
        )
        for ex in parsed:
            n_pos = sum(1 for x in ex.hard_labels if x >= 0.5)
            n_neg = sum(1 for x in ex.hard_labels if x < 0.5)
            if n_pos >= 1 and n_neg >= min_neg:
                raw_examples.append(ex)
                # Collect clean negative blocks (# File + untouched context lines) for optional distractor mixing
                cur_neg: list[str] = []
                for it, lbl in zip(ex.items, ex.hard_labels):
                    if lbl < 0.5 and not it.startswith("# File: "):
                        cur_neg.append(it)
                if len(cur_neg) >= 6:
                    neg_blocks.append((ex.source_id, cur_neg[:40]))

    if not add_distractors or len(neg_blocks) < 2:
        return [
            ex
            for ex in raw_examples
            if (sum(1 for x in ex.hard_labels if x >= 0.5) / max(1, len(ex.hard_labels))) <= max_pos_frac
        ]

    rng = random.Random(seed)
    enriched: list[SpotlightExample] = []
    target_cap = max(24, max_items // 2)
    for ex in raw_examples:
        t_items = list(ex.items[:target_cap])
        t_labels = list(ex.hard_labels[:target_cap])
        if sum(1 for x in t_labels if x >= 0.5) == 0:
            continue
        blocks: list[tuple[list[str], list[float]]] = [(t_items, t_labels)]
        rem = max(0, max_items - len(t_items))
        candidates = [b for sid, b in neg_blocks if sid != ex.source_id]
        rng.shuffle(candidates)
        for blk in candidates:
            if rem < 4:
                break
            fname = blk[0].split(" | ", 1)[0] if " | " in blk[0] else "distractor.txt"
            take = min(len(blk), max(6, max_items // 5), rem - 1)
            b_items = [f"# File: {fname}"] + blk[:take]
            b_labels = [0.0] * len(b_items)
            blocks.append((b_items, b_labels))
            rem -= len(b_items)
        # Shuffle file-block order so target code appears uniformly at start, middle, or end of prompt
        rng.shuffle(blocks)
        items = [x for b_it, _ in blocks for x in b_it]
        labels = [y for _, b_lb in blocks for y in b_lb]
        n_pos = sum(1 for x in labels if x >= 0.5)
        if n_pos >= 1 and (n_pos / max(1, len(labels))) <= max_pos_frac:
            enriched.append(
                SpotlightExample(
                    query=ex.query,
                    items=items,
                    hard_labels=labels,
                    soft_scores=ex.soft_scores,
                    source_id=ex.source_id,
                    meta=ex.meta,
                )
            )
    return enriched


def load_jsonl_examples(path: str | Path) -> list[SpotlightExample]:
    """Loads pre-built or Option-A distilled JSONL examples (`query`, `items`/`lines`, `labels`, `soft_scores?`)."""
    examples: list[SpotlightExample] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "patch" in row and "items" not in row and "lines" not in row:
                q = row.get("problem_statement") or row.get("question") or row.get("query") or ""
                examples.extend(
                    parse_unified_diff_to_items(
                        row["patch"],
                        query=str(q),
                        source_id=str(row.get("instance_id", f"row-{idx}")),
                    )
                )
                continue
            items = list(row.get("items") or row.get("lines") or [])
            query = str(row.get("query") or row.get("question") or "")
            hard = [float(x) for x in (row.get("hard_labels") or row.get("labels") or [0.0] * len(items))]
            soft_raw = row.get("soft_scores") or row.get("scores")
            soft = [float(x) for x in soft_raw] if soft_raw is not None else None
            if items and query and len(hard) == len(items):
                if soft is not None and len(soft) != len(items):
                    soft = None
                examples.append(
                    SpotlightExample(
                        query=query,
                        items=items,
                        hard_labels=hard,
                        soft_scores=soft,
                        source_id=str(row.get("id", f"row-{idx}")),
                    )
                )
    return examples


def fetch_option_a_soft_scores(
    url: str,
    query: str,
    items: Sequence[str],
    *,
    timeout: float = 30.0,
) -> list[float]:
    """Queries a running `hix2` Option A `POST /v1/spotlight` server for teacher soft scores."""
    payload = json.dumps(
        {
            "query": query,
            "items": list(items),
            "top_k": 0,
            "threshold": 0.0,
            "return_scores": True,
        }
    ).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if "scores" in data and len(data["scores"]) == len(items):
        raw = [float(x) for x in data["scores"]]
    else:
        raw = [0.0] * len(items)
        for r in data.get("results", []):
            li = int(r["line"]) - 1
            if 0 <= li < len(raw):
                raw[li] = float(r["score"])
    # Normalize uncalibrated attention mass into [0, 1] soft targets
    mx = max(raw) if raw else 1.0
    if mx > 1.0 or (mx > 0.0 and not data.get("calibrated", False)):
        raw = [min(1.0, max(0.0, v / max(mx, 1e-6))) for v in raw]
    return raw


# ---------------------------------------------------------------------------
# Prompt tokenization + item span weights + HF backbone extraction
# ---------------------------------------------------------------------------


def build_prompt_and_item_weights(
    tokenizer: Any,
    items: Sequence[str],
    query: str,
) -> tuple[list[int], int, int, int, int, list[list[tuple[int, float]]]]:
    """Tokenizes `LFM3` chat-template prompt and maps context tokens to item indices."""
    prefix = "<|startoftext|><|im_start|>user\n"
    ctx_text = "\n".join(items) + "\n"
    sep = "\nQuery: "
    suffix = "<|im_end|>\n<|im_start|>assistant\n<think></think>"

    full_text = prefix + ctx_text + sep + query + suffix
    ctx_c0 = len(prefix)
    ctx_c1 = ctx_c0 + len(ctx_text)
    q_c0 = ctx_c1 + len(sep)
    q_c1 = q_c0 + len(query)

    # Compute character spans matching HF tokenizer `offset_mapping`
    item_spans: list[tuple[int, int]] = []
    cur = 0
    for it in items:
        clen = len(it)
        item_spans.append((cur, cur + clen))
        cur += clen + 1  # '\n'

    enc = tokenizer(full_text, return_offsets_mapping=True, add_special_tokens=False)
    ids: list[int] = [int(x) for x in enc["input_ids"]]
    offsets: list[tuple[int, int]] = [(int(a), int(b)) for a, b in enc["offset_mapping"]]

    ctx_t0 = len(ids)
    ctx_t1 = 0
    q_t0 = len(ids)
    q_t1 = 0
    for ti, (a, b) in enumerate(offsets):
        if b > ctx_c0 and a < ctx_c1:
            ctx_t0 = min(ctx_t0, ti)
            ctx_t1 = ti + 1
        if b > q_c0 and a < q_c1:
            q_t0 = min(q_t0, ti)
            q_t1 = ti + 1
    if q_t0 < ctx_t1:
        q_t0 = ctx_t1
    if q_t1 <= q_t0:
        q_t1 = min(len(ids), q_t0 + 1)

    item_weights: list[list[tuple[int, float]]] = [[] for _ in range(len(items))]
    for rel, ti in enumerate(range(ctx_t0, ctx_t1)):
        sa, sb = offsets[ti]
        la = max(sa, ctx_c0) - ctx_c0
        lb = min(sb, ctx_c1) - ctx_c0
        if lb <= la:
            continue
        overlaps: list[tuple[int, int]] = []
        tot_c = 0
        for li, (ia, ib) in enumerate(item_spans):
            if ib <= la:
                continue
            if ia >= lb:
                break
            ov = min(lb, ib) - max(la, ia)
            if ov > 0:
                overlaps.append((li, ov))
                tot_c += ov
        if tot_c > 0:
            for li, ov in overlaps:
                item_weights[li].append((rel, ov / float(tot_c)))

    return ids, ctx_t0, ctx_t1, q_t0, q_t1, item_weights


def _resolve_model_dir(model_name_or_dir: str) -> Path:
    p = Path(model_name_or_dir)
    if p.exists():
        return p
    from huggingface_hub import snapshot_download  # type: ignore

    allow = [
        "*.json",
        "*.py",
        "chat_template*",
        "tokenizer*",
        "model.safetensors",
        "model-*.safetensors",
        "model.safetensors.index.json",
    ]
    try:
        return Path(snapshot_download(model_name_or_dir, allow_patterns=allow, local_files_only=True))
    except Exception:
        return Path(snapshot_download(model_name_or_dir, allow_patterns=allow))


def _load_text_only_safetensors(model_dir: Path, strip_prefix: str = "") -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file  # type: ignore

    idx_path = model_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        files = sorted({v for k, v in idx.get("weight_map", {}).items() if not strip_prefix or k.startswith(strip_prefix)})
    else:
        files = ["model.safetensors"]

    out: dict[str, torch.Tensor] = {}
    for fname in files:
        sd = load_file(str(model_dir / fname))
        for k, v in sd.items():
            if not strip_prefix:
                out[k] = v
            elif k.startswith(strip_prefix):
                out[k[len(strip_prefix) :]] = v
    return out


def _clean_lfm3_rope_params(raw_txt_cfg: dict[str, Any]) -> dict[str, Any]:
    cfg = dict(raw_txt_cfg)
    rp = cfg.get("rope_parameters")
    if isinstance(rp, dict):
        cleaned = {}
        for lt, params in rp.items():
            if isinstance(params, dict):
                p = dict(params)
                if p.get("rope_type", "default") == "default":
                    p.pop("factor", None)
                cleaned[lt] = p
            else:
                cleaned[lt] = params
        cfg["rope_parameters"] = cleaned
    return cfg


def load_lfm3_text_backbone(model_name_or_dir: str, device: torch.device, dtype: torch.dtype) -> tuple[Any, Any, nn.ModuleList]:
    """Loads `LiquidAI/LFM3-Omni-2B` (text backbone only) or `LFM3-1.7B` / `2B`."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # type: ignore
    from transformers.dynamic_module_utils import get_class_from_dynamic_module  # type: ignore

    model_dir = _resolve_model_dir(model_name_or_dir)
    raw_cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)

    if raw_cfg.get("model_type") == "lfm3_omni" and isinstance(raw_cfg.get("text_config"), dict):
        # Load text-only Lfm3Model directly from model.language_model.* tensors (skips audio & vision towers)
        Lfm3Config = get_class_from_dynamic_module("configuration_lfm3.Lfm3Config", str(model_dir), local_files_only=True)
        Lfm3Model = get_class_from_dynamic_module("modeling_lfm3.Lfm3Model", str(model_dir), local_files_only=True)
        txt_cfg = Lfm3Config(**_clean_lfm3_rope_params(raw_cfg["text_config"]))
        old_dtype = torch.get_default_dtype()
        torch.set_default_dtype(dtype if dtype != torch.float16 else torch.float16)
        try:
            model = Lfm3Model(txt_cfg)
        finally:
            torch.set_default_dtype(old_dtype)
        lm_sd = _load_text_only_safetensors(model_dir, strip_prefix="model.language_model.")
        if not lm_sd:
            lm_sd = _load_text_only_safetensors(model_dir, strip_prefix="language_model.")
        model.load_state_dict(lm_sd, strict=True)
        model = model.to(device=device, dtype=dtype)
    else:
        cfg = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            config=cfg,
            torch_dtype=dtype,
            trust_remote_code=True,
            local_files_only=True,
        ).to(device)

    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    inner = getattr(model, "model", model)
    layers = getattr(inner, "layers")
    return tok, model, layers


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_slice(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, n_heads, seq_slice, D], cos/sin: [B, seq_slice, D]
    c = cos.unsqueeze(1).float()
    s = sin.unsqueeze(1).float()
    out = (x.float() * c) + (_rotate_half(x.float()) * s)
    return out.to(dtype=x.dtype)


def extract_global_qk_states(
    model: Any,
    layers: nn.ModuleList,
    input_ids: torch.Tensor,  # [1, seq]
    q_t0: int,
    q_t1: int,
    global_layer_indices: Sequence[int] = GLOBAL_ATTN_LAYERS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Hooks ONLY the 6 global attention layers and returns `(q_rope, k_rope)`.

    - `q_rope`: `[n_global, n_q, q_len, head_dim]` (query slice `q_t0:q_t1`)
    - `k_rope`: `[n_global, n_kv, q_t1, head_dim]` (key slice `0:q_t1`)
    Avoids materializing `seq x seq` attention maps across all 24 layers.
    """
    captured_q: dict[int, torch.Tensor] = {}
    captured_k: dict[int, torch.Tensor] = {}
    hooks = []

    def make_pre_hook(global_idx: int):
        def pre_hook_fn(mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            hidden_states = kwargs.get("hidden_states", args[0] if args else None)
            pos_emb = kwargs.get("position_embeddings", args[1] if len(args) > 1 else None)
            if hidden_states is None or pos_emb is None:
                return
            bsz = hidden_states.shape[0]
            head_dim = getattr(mod, "head_dim", HEAD_DIM)
            h_q = hidden_states[:, q_t0:q_t1, :]
            h_k = hidden_states[:, :q_t1, :]
            q = mod.q_proj(h_q).view(bsz, q_t1 - q_t0, -1, head_dim)
            k = mod.k_proj(h_k).view(bsz, q_t1, -1, head_dim)
            if hasattr(mod, "q_norm"):
                q = mod.q_norm(q)
            if hasattr(mod, "k_norm"):
                k = mod.k_norm(k)
            q = q.transpose(1, 2)  # [B, n_q, q_len, D]
            k = k.transpose(1, 2)  # [B, n_kv, q_t1, D]
            cos, sin = pos_emb
            q = _apply_rotary_slice(q, cos[:, q_t0:q_t1, :], sin[:, q_t0:q_t1, :])
            k = _apply_rotary_slice(k, cos[:, :q_t1, :], sin[:, :q_t1, :])
            captured_q[global_idx] = q[0]
            captured_k[global_idx] = k[0]

        return pre_hook_fn

    for gi, li in enumerate(global_layer_indices):
        hooks.append(layers[li].self_attn.register_forward_pre_hook(make_pre_hook(gi), with_kwargs=True))
    try:
        model(input_ids=input_ids, use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    if len(captured_q) != len(global_layer_indices):
        raise RuntimeError(f"Expected {len(global_layer_indices)} global Q/K hooks, captured {len(captured_q)}")

    q_all = torch.stack([captured_q[gi] for gi in range(len(global_layer_indices))], dim=0)
    k_all = torch.stack([captured_k[gi] for gi in range(len(global_layer_indices))], dim=0)
    return q_all, k_all


def compute_attn_mass_from_qk(
    q_states: torch.Tensor,  # [n_global, n_q, q_len, head_dim]
    k_states: torch.Tensor,  # [n_global, n_kv, q_t1, head_dim]
    ctx_t0: int,
    ctx_t1: int,
    q_t0: int,
    head_inv_temps: torch.Tensor,  # [n_global, n_q]
) -> torch.Tensor:
    """Computes exact pre-softmax temperature-scaled causal `[n_global * n_q, ctx_len]` attention mass."""
    n_global, n_q, q_len, head_dim = q_states.shape
    n_kv = k_states.shape[1]
    q_t1 = k_states.shape[2]
    k_exp = k_states.repeat_interleave(n_q // n_kv, dim=1) if n_kv != n_q else k_states

    scale = (head_dim**-0.5) * head_inv_temps.to(device=q_states.device, dtype=torch.float32).reshape(n_global, n_q, 1, 1)
    scores = torch.matmul(q_states.float(), k_exp.float().transpose(-1, -2)) * scale  # [n_g, n_q, q_len, q_t1]

    # Exact causal mask for query tokens at positions [q_t0 .. q_t1 - 1]
    q_pos = torch.arange(q_t0, q_t0 + q_len, device=scores.device).unsqueeze(1)
    k_pos = torch.arange(0, q_t1, device=scores.device).unsqueeze(0)
    causal_invalid = k_pos > q_pos  # [q_len, q_t1]
    scores = scores.masked_fill(causal_invalid.unsqueeze(0).unsqueeze(0), -1e9)

    probs = F.softmax(scores, dim=-1)
    # Average causal probe->context mass over query tokens [q_t0:q_t1] onto context [ctx_t0:ctx_t1]
    mass = probs[:, :, :, ctx_t0:ctx_t1].mean(dim=2)  # [n_g, n_q, ctx_len]
    return mass.reshape(n_global * n_q, ctx_t1 - ctx_t0)


def extract_global_attn_mass_hf(
    model: Any,
    layers: nn.ModuleList,
    input_ids: torch.Tensor,  # [1, seq]
    ctx_t0: int,
    ctx_t1: int,
    q_t0: int,
    q_t1: int,
    head_inv_temps: torch.Tensor,  # [6, 16]
) -> torch.Tensor:
    """Runs one forward pass and computes differentiable `[96, ctx_len]` query->context attention mass."""
    q_all, k_all = extract_global_qk_states(model, layers, input_ids, q_t0=q_t0, q_t1=q_t1)
    return compute_attn_mass_from_qk(q_all, k_all, ctx_t0=ctx_t0, ctx_t1=ctx_t1, q_t0=q_t0, head_inv_temps=head_inv_temps)


# ---------------------------------------------------------------------------
# Held-out Retrieval & Calibration Metrics
# ---------------------------------------------------------------------------


def _binary_auroc(scores: Sequence[float], labels: Sequence[float]) -> float | None:
    pairs = sorted(zip(scores, labels), key=lambda x: x[0], reverse=True)
    n_pos = sum(1 for _, y in pairs if y >= 0.5)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    # Exact rank-sum Mann-Whitney U with tie averaging
    tps = 0.0
    rank_sum_pos = 0.0
    i = 0
    while i < len(pairs):
        j = i + 1
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        pos_in_tie = sum(1 for k in range(i, j) if pairs[k][1] >= 0.5)
        rank_sum_pos += pos_in_tie * avg_rank
        tps += pos_in_tie
        i = j
    # Note pairs are sorted descending, so higher score has smaller rank index; convert:
    u = n_pos * n_neg + 0.5 * n_pos * (n_pos + 1) - rank_sum_pos
    return float(u / (n_pos * n_neg))


def score_examples_metrics(
    logits_and_labels: Sequence[tuple[torch.Tensor, torch.Tensor]],
) -> dict[str, float]:
    """Computes Hit@K, Recall@K, MRR@10, Macro/Micro AUROC, and calibration BCE across examples."""
    hit_k = {1: 0, 3: 0, 5: 0, 10: 0}
    rec_k = {3: 0.0, 5: 0.0, 10: 0.0}
    mrr_sum = 0.0
    macro_aucs: list[float] = []
    all_scores: list[float] = []
    all_labels: list[float] = []
    pos_probs: list[float] = []
    neg_probs: list[float] = []
    bce_total = 0.0
    n_valid = 0

    for logits_t, hard_t in logits_and_labels:
        logits_f = logits_t.detach().float().cpu()
        labels_f = hard_t.detach().float().cpu()
        probs_f = torch.sigmoid(logits_f)
        scores = probs_f.tolist()
        labels = labels_f.tolist()
        n_pos = sum(1 for y in labels if y >= 0.5)
        if n_pos == 0 or len(labels) < 2:
            continue
        n_valid += 1
        bce_total += float(F.binary_cross_entropy_with_logits(logits_f, labels_f).item())

        order = sorted(range(len(scores)), key=lambda idx: scores[idx], reverse=True)
        for k in (1, 3, 5, 10):
            top = order[: min(k, len(order))]
            hits = sum(1 for idx in top if labels[idx] >= 0.5)
            if hits > 0:
                hit_k[k] += 1
            if k in rec_k:
                rec_k[k] += hits / float(n_pos)

        rr = 0.0
        for rank, idx in enumerate(order[:10], start=1):
            if labels[idx] >= 0.5:
                rr = 1.0 / rank
                break
        mrr_sum += rr

        ex_auc = _binary_auroc(scores, labels)
        if ex_auc is not None:
            macro_aucs.append(ex_auc)
        all_scores.extend(scores)
        all_labels.extend(labels)
        for p, y in zip(scores, labels):
            if y >= 0.5:
                pos_probs.append(p)
            else:
                neg_probs.append(p)

    denom = float(max(1, n_valid))
    micro_auc = _binary_auroc(all_scores, all_labels)
    return {
        "n_examples": float(n_valid),
        "bce": bce_total / denom,
        "hit@1": hit_k[1] / denom,
        "hit@3": hit_k[3] / denom,
        "hit@5": hit_k[5] / denom,
        "hit@10": hit_k[10] / denom,
        "recall@3": rec_k[3] / denom,
        "recall@5": rec_k[5] / denom,
        "recall@10": rec_k[10] / denom,
        "mrr@10": mrr_sum / denom,
        "macro_auroc": (sum(macro_aucs) / len(macro_aucs)) if macro_aucs else 0.5,
        "micro_auroc": micro_auc if micro_auc is not None else 0.5,
        "pos_mean_prob": (sum(pos_probs) / len(pos_probs)) if pos_probs else 0.0,
        "neg_mean_prob": (sum(neg_probs) / len(neg_probs)) if neg_probs else 0.0,
    }


@torch.no_grad()
def evaluate_cached_head(
    head: SpotlightHeadModule,
    cached_items: Sequence[dict[str, Any]],
    device: torch.device,
) -> dict[str, float]:
    """Evaluates `head` on pre-extracted `(q_rope, k_rope)` examples."""
    head.eval()
    inv_t = head.head_inv_temps()
    pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    for rec in cached_items:
        q_t = rec["q"].to(device)
        k_t = rec["k"].to(device)
        attn_mass = compute_attn_mass_from_qk(
            q_t,
            k_t,
            ctx_t0=rec["ctx_t0"],
            ctx_t1=rec["ctx_t1"],
            q_t0=rec["q_t0"],
            head_inv_temps=inv_t,
        )
        fm, fx, fs, fl = pool_item_attention_features(attn_mass, rec["item_weights"])
        logits = head.forward_from_pooled(fm, fx, fs, fl)
        pairs.append((logits, rec["hard_labels"]))
    return score_examples_metrics(pairs)


def prepare_example_for_max_seq(
    tokenizer: Any,
    ex: SpotlightExample,
    max_seq_len: int,
) -> tuple[list[int], int, int, int, int, list[list[tuple[int, float]]], list[float], list[float] | None] | None:
    """Truncates negative tail items cleanly in O(1) tokenizer passes if prompt exceeds `max_seq_len`."""
    cur_items = list(ex.items)
    cur_hard = list(ex.hard_labels)
    cur_soft = list(ex.soft_scores) if ex.soft_scores is not None else None
    if len(cur_items) < 4:
        return None

    ids, c0, c1, q0, q1, iw = build_prompt_and_item_weights(tokenizer, cur_items, ex.query)
    if len(ids) > max_seq_len:
        non_ctx_toks = len(ids) - max(0, c1 - c0)
        budget = max(32, max_seq_len - non_ctx_toks - 16)
        item_toks = [max(4, len(w)) for w in iw]
        pos_toks = sum(t for t, h in zip(item_toks, cur_hard) if h >= 0.5)
        neg_budget = max(16, budget - pos_toks)
        kept_idx: list[int] = []
        used_neg = 0
        for i, (t, h) in enumerate(zip(item_toks, cur_hard)):
            if h >= 0.5:
                kept_idx.append(i)
            elif used_neg + t <= neg_budget:
                kept_idx.append(i)
                used_neg += t
        cur_items = [cur_items[i] for i in kept_idx]
        cur_hard = [cur_hard[i] for i in kept_idx]
        cur_soft = [cur_soft[i] for i in kept_idx] if cur_soft is not None else None
        if len(cur_items) < 4:
            return None
        ids, c0, c1, q0, q1, iw = build_prompt_and_item_weights(tokenizer, cur_items, ex.query)

    # Guard edge case where estimation slightly overshot max_seq_len
    while len(ids) > max_seq_len and len(cur_items) >= 4:
        neg_indices = [i for i, h in enumerate(cur_hard) if h < 0.5]
        if not neg_indices:
            return None
        drop_n = max(1, len(neg_indices) // 4)
        drop_set = set(neg_indices[-drop_n:])
        cur_items = [v for i, v in enumerate(cur_items) if i not in drop_set]
        cur_hard = [v for i, v in enumerate(cur_hard) if i not in drop_set]
        cur_soft = [v for i, v in enumerate(cur_soft) if i not in drop_set] if cur_soft is not None else None
        if len(cur_items) < 4:
            return None
        ids, c0, c1, q0, q1, iw = build_prompt_and_item_weights(tokenizer, cur_items, ex.query)

    if len(ids) > max_seq_len or sum(1 for x in cur_hard if x >= 0.5) == 0 or sum(1 for x in cur_hard if x < 0.5) == 0:
        return None
    return ids, c0, c1, q0, q1, iw, cur_hard, cur_soft


# ---------------------------------------------------------------------------
# Synthetic dry-run (verifies dataset formatting, loss decrease & export)
# ---------------------------------------------------------------------------


def make_synthetic_swe_examples(num_examples: int = 8, num_items: int = 24, seed: int = 42) -> list[SpotlightExample]:
    g = torch.Generator().manual_seed(seed)
    examples: list[SpotlightExample] = []
    for ei in range(num_examples):
        pos_idx = int(torch.randint(0, num_items, (1,), generator=g).item())
        items = []
        labels = []
        soft = []
        for ii in range(num_items):
            if ii == pos_idx:
                items.append(f"src/model/lfm3/loader.zig | fn loadBackboneWeights(prefix: TextPrefix) // target_{ei}")
                labels.append(1.0)
                soft.append(0.92)
            else:
                items.append(f"src/util/noise_{ii}.zig | const dummy_{ei}_{ii}: u32 = {ii};")
                labels.append(0.0)
                soft.append(0.04)
        examples.append(
            SpotlightExample(
                query=f"Fix LFM3-Omni text backbone prefix loading for target_{ei}",
                items=items,
                hard_labels=labels,
                soft_scores=soft,
                source_id=f"synth-{ei}",
            )
        )
    return examples


def run_synthetic_dry_run(
    out_path: str | Path,
    *,
    device: torch.device,
    steps: int = 60,
    lr: float = 0.05,
    mlp_hidden: int = 32,
    alpha: float = 0.5,
    beta_rank: float = 0.25,
    seed: int = 42,
) -> dict[str, Any]:
    """End-to-end synthetic training dry-run verifying loss decrease and safetensors export."""
    torch.manual_seed(seed)
    examples = make_synthetic_swe_examples(num_examples=6, num_items=20, seed=seed)
    head = SpotlightHeadModule(mlp_hidden=mlp_hidden).to(device)
    dummy_layers = nn.ModuleList([nn.Module() for _ in range(max(GLOBAL_ATTN_LAYERS) + 1)])
    for li in GLOBAL_ATTN_LAYERS:
        attn = nn.Module()
        attn.q_proj = nn.Linear(32, 32, bias=False, device=device)
        attn.k_proj = nn.Linear(32, 32, bias=False, device=device)
        dummy_layers[li].self_attn = attn
    lora_wrapped = attach_global_qk_lora(dummy_layers, rank=4, alpha=8.0)

    params = list(head.parameters()) + [p for _, _, m in lora_wrapped for p in (m.lora_a, m.lora_b)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)

    q_in = torch.randn((len(examples), 32), device=device)
    item_vecs = []
    item_weights = []
    for ei, ex in enumerate(examples):
        n_it = len(ex.items)
        vecs = torch.randn((n_it, 32), device=device) * 0.1
        for ii, lbl in enumerate(ex.hard_labels):
            if lbl >= 0.5:
                vecs[ii] += 1.5 * q_in[ei]
        item_vecs.append(vecs)
        item_weights.append([[(ii, 1.0)] for ii in range(n_it)])

    losses: list[float] = []
    for _step in range(steps):
        opt.zero_grad()
        total_loss = torch.zeros((), device=device)
        for ei, ex in enumerate(examples):
            n_it = len(ex.items)
            q_proj_out = dummy_layers[2].self_attn.q_proj(q_in[ei : ei + 1])  # [1, 32]
            k_proj_out = dummy_layers[2].self_attn.k_proj(item_vecs[ei])  # [n_it, 32]
            base_logits = (q_proj_out @ k_proj_out.T).squeeze(0) / math.sqrt(32.0)  # [n_it]

            inv_t = head.head_inv_temps().reshape(TOTAL_HEADS, 1)
            raw_scores = torch.zeros((TOTAL_HEADS, n_it), device=device)
            raw_scores[0] = base_logits + torch.tensor(ex.hard_labels, device=device) * 2.5
            raw_scores[83] = base_logits * 0.8 + torch.tensor(ex.hard_labels, device=device) * 1.8
            attn_mass = F.softmax(raw_scores * inv_t, dim=-1)

            f_mean, f_max, f_sum, f_log = pool_item_attention_features(attn_mass, item_weights[ei])
            logits = head.forward_from_pooled(f_mean, f_max, f_sum, f_log)
            hard_t = torch.tensor(ex.hard_labels, device=device, dtype=torch.float32)
            soft_t = torch.tensor(ex.soft_scores, device=device, dtype=torch.float32) if ex.soft_scores else None
            loss, _ = compute_spotlight_loss(logits, hard_t, soft_t, alpha=alpha, beta_rank=beta_rank)
            total_loss = total_loss + loss / len(examples)
        total_loss.backward()
        opt.step()
        losses.append(float(total_loss.detach()))

    saved = head.save_safetensors(out_path)
    loaded_tensors, loaded_meta = load_safetensors_f32(saved)

    with torch.no_grad():
        ex0 = examples[0]
        n_it = len(ex0.items)
        q_proj_out = dummy_layers[2].self_attn.q_proj(q_in[0:1])
        k_proj_out = dummy_layers[2].self_attn.k_proj(item_vecs[0])
        base_logits = (q_proj_out @ k_proj_out.T).squeeze(0) / math.sqrt(32.0)
        raw_scores = torch.zeros((TOTAL_HEADS, n_it), device=device)
        raw_scores[0] = base_logits + torch.tensor(ex0.hard_labels, device=device) * 2.5
        raw_scores[83] = base_logits * 0.8 + torch.tensor(ex0.hard_labels, device=device) * 1.8
        attn_mass = F.softmax(raw_scores * head.head_inv_temps().reshape(TOTAL_HEADS, 1), dim=-1)
        fm, fx, fs, fl = pool_item_attention_features(attn_mass, item_weights[0])
        probs = torch.sigmoid(head.forward_from_pooled(fm, fx, fs, fl)).tolist()

    return {
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "loss_decreased": losses[-1] < losses[0] * 0.5,
        "saved_path": str(saved),
        "tensor_keys": sorted(loaded_tensors.keys()),
        "metadata": loaded_meta,
        "pos_prob": max(p for p, y in zip(probs, ex0.hard_labels) if y >= 0.5),
        "neg_max_prob": max(p for p, y in zip(probs, ex0.hard_labels) if y < 0.5),
        "lora_params_count": len(lora_wrapped),
    }


def _cache_qk_examples(
    model: Any,
    layers: nn.ModuleList,
    tok: Any,
    examples: Sequence[SpotlightExample],
    device: torch.device,
    max_seq_len: int,
    label: str,
) -> list[dict[str, Any]]:
    cached: list[dict[str, Any]] = []
    t0 = time.time()
    skipped = 0
    for idx, ex in enumerate(examples):
        prep = prepare_example_for_max_seq(tok, ex, max_seq_len=max_seq_len)
        if prep is None:
            skipped += 1
            continue
        ids, c0, c1, q0, q1, iw, hard_l, soft_l = prep
        input_ids = torch.tensor([ids], device=device, dtype=torch.long)
        with torch.no_grad():
            q_all, k_all = extract_global_qk_states(model, layers, input_ids, q_t0=q0, q_t1=q1)
        cached.append(
            {
                "q": q_all.detach().cpu(),
                "k": k_all.detach().cpu(),
                "ctx_t0": c0,
                "ctx_t1": c1,
                "q_t0": q0,
                "q_t1": q1,
                "item_weights": iw,
                "hard_labels": torch.tensor(hard_l, dtype=torch.float32),
                "soft_scores": torch.tensor(soft_l, dtype=torch.float32) if soft_l is not None else None,
            }
        )
        if (idx + 1) % 50 == 0 or (idx + 1) == len(examples):
            print(f"[cache:{label}] {idx + 1}/{len(examples)} kept={len(cached)} skipped={skipped} ({time.time() - t0:.1f}s)")
    return cached


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train LFM3-Omni-2B Spotlight sidecar head")
    ap.add_argument("--model", default="LiquidAI/LFM3-Omni-2B", help="HF repo or local LFM3 dir")
    ap.add_argument("--out", default="spotlight_head.safetensors", help="Output safetensors path")
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--from-git-repo", action="append", default=[], help="Extract free SWE git-diff examples from repo (repeatable)")
    ap.add_argument("--commits", type=int, default=120, help="Max git commits to parse per repo")
    ap.add_argument("--context-lines", type=int, default=12, help="Unified diff context lines per hunk")
    ap.add_argument("--add-distractors", action="store_true", help="Mix distractor code blocks from unrelated commits")
    ap.add_argument("--swe-jsonl", default=None, help="JSONL with SWE patches or items/labels (train)")
    ap.add_argument("--eval-jsonl", default=None, help="Held-out eval JSONL (if omitted, uses --eval-frac split)")
    ap.add_argument("--eval-frac", type=float, default=0.2, help="Fraction of examples held out for eval when --eval-jsonl is unset")
    ap.add_argument("--distill-jsonl", default=None, help="JSONL with Option A soft scores")
    ap.add_argument("--option-a-url", default=None, help="Live Option A POST /v1/spotlight URL for distillation")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=3e-2)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--mlp-hidden", type=int, default=64, help="0 disables 2-layer MLP (linear-only head)")
    ap.add_argument("--lora-rank", type=int, default=0, help="Optional Q/K LoRA rank on 6 global layers only")
    ap.add_argument("--lora-alpha", type=float, default=16.0)
    ap.add_argument("--merge-lora-out", default=None, help="Optional dir to save merged Q/K LoRA weights")
    ap.add_argument("--alpha", type=float, default=0.5, help="Hard BCE vs soft BCE distillation weight")
    ap.add_argument("--beta-rank", type=float, default=0.35, help="Listwise ranking loss weight")
    ap.add_argument("--pos-weight-cap", type=float, default=4.0, help="Positive class BCE weight cap")
    ap.add_argument("--max-items", type=int, default=160)
    ap.add_argument("--max-seq-len", type=int, default=2048, help="Truncate negative tail items if prompt exceeds length")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cache-qk", default=None, help="Optional .pt cache path to save/load extracted Q/K tensors")
    ap.add_argument("--save-eval-json", default=None, help="Optional JSON path to save before/after eval report")
    ap.add_argument("--dry-run", action="store_true", help="Run synthetic dry-run without HF weights")
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    if args.dry_run:
        res = run_synthetic_dry_run(
            args.out,
            device=device,
            lr=max(args.lr, 0.03),
            mlp_hidden=args.mlp_hidden,
            alpha=args.alpha,
            beta_rank=args.beta_rank,
            seed=args.seed,
        )
        print(json.dumps(res, indent=2))
        return 0 if res["loss_decreased"] else 1

    examples: list[SpotlightExample] = []
    for repo in args.from_git_repo:
        examples.extend(
            extract_swe_examples_from_git(
                repo,
                max_commits=args.commits,
                max_items=args.max_items,
                context_lines=args.context_lines,
                add_distractors=args.add_distractors,
                seed=args.seed,
            )
        )
    if args.swe_jsonl:
        examples.extend(load_jsonl_examples(args.swe_jsonl))
    if args.distill_jsonl:
        examples.extend(load_jsonl_examples(args.distill_jsonl))
    if not examples:
        raise SystemExit("No training examples loaded; pass --from-git-repo, --swe-jsonl, --distill-jsonl, or --dry-run")

    if args.eval_jsonl:
        train_examples = examples
        eval_examples = load_jsonl_examples(args.eval_jsonl)
    elif args.eval_frac > 0.0 and len(examples) >= 10:
        rng = random.Random(args.seed)
        shuffled = list(examples)
        rng.shuffle(shuffled)
        n_eval = max(2, int(round(len(shuffled) * args.eval_frac)))
        eval_examples = shuffled[:n_eval]
        train_examples = shuffled[n_eval:]
    else:
        train_examples = examples
        eval_examples = []

    if args.option_a_url:
        for ex in train_examples:
            if ex.soft_scores is None:
                ex.soft_scores = fetch_option_a_soft_scores(args.option_a_url, ex.query, ex.items)

    dtype = resolve_backbone_dtype(device, args.dtype)
    head = SpotlightHeadModule(mlp_hidden=args.mlp_hidden).to(device)
    baseline_head = SpotlightHeadModule(mlp_hidden=0, init_temp=1.0).to(device)

    report: dict[str, Any] = {
        "model": args.model,
        "device": str(device),
        "dtype": str(dtype),
        "train_raw": len(train_examples),
        "eval_raw": len(eval_examples),
        "lora_rank": args.lora_rank,
        "mlp_hidden": args.mlp_hidden,
    }

    if args.lora_rank <= 0:
        # Fast exact cached Q/K mode: extract 6 global layers' RoPE Q/K once (or load --cache-qk), then train head cleanly in seconds
        cache_path = Path(args.cache_qk) if args.cache_qk else None
        if cache_path is not None and cache_path.is_file():
            blob = torch.load(str(cache_path), map_location="cpu", weights_only=False)
            train_cached = blob["train"]
            eval_cached = blob["eval"]
            print(f"[cache:loaded] {cache_path} train={len(train_cached)} eval={len(eval_cached)}")
        else:
            tok, model, layers = load_lfm3_text_backbone(args.model, device, dtype)
            train_cached = _cache_qk_examples(model, layers, tok, train_examples, device, args.max_seq_len, "train")
            eval_cached = _cache_qk_examples(model, layers, tok, eval_examples, device, args.max_seq_len, "eval") if eval_examples else []
            del model, layers
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if cache_path is not None:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"train": train_cached, "eval": eval_cached}, str(cache_path))
                print(f"[cache:saved] {cache_path}")

        if eval_cached:
            base_eval = evaluate_cached_head(baseline_head, eval_cached, device)
            report["eval_before"] = base_eval
            print(f"[eval:before] {json.dumps(base_eval)}")

        opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.lr * 0.05)
        best_eval_score = -1.0
        best_state: dict[str, torch.Tensor] | None = None
        rng_tr = random.Random(args.seed)

        for epoch in range(args.epochs):
            head.train()
            order = list(range(len(train_cached)))
            rng_tr.shuffle(order)
            ep_loss = 0.0
            opt.zero_grad()
            accum = 0
            batch_sz = 8
            for step_i, idx in enumerate(order):
                rec = train_cached[idx]
                q_t = rec["q"].to(device)
                k_t = rec["k"].to(device)
                attn_mass = compute_attn_mass_from_qk(
                    q_t,
                    k_t,
                    ctx_t0=rec["ctx_t0"],
                    ctx_t1=rec["ctx_t1"],
                    q_t0=rec["q_t0"],
                    head_inv_temps=head.head_inv_temps(),
                )
                fm, fx, fs, fl = pool_item_attention_features(attn_mass, rec["item_weights"])
                logits = head.forward_from_pooled(fm, fx, fs, fl)
                hard_t = rec["hard_labels"].to(device)
                soft_t = rec["soft_scores"].to(device) if rec["soft_scores"] is not None else None
                loss, _ = compute_spotlight_loss(
                    logits, hard_t, soft_t, alpha=args.alpha, beta_rank=args.beta_rank, pos_weight_cap=args.pos_weight_cap
                )
                (loss / min(batch_sz, len(order) - (step_i // batch_sz) * batch_sz)).backward()
                ep_loss += float(loss.detach())
                accum += 1
                if accum >= batch_sz or step_i == len(order) - 1:
                    torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
                    opt.step()
                    opt.zero_grad()
                    accum = 0
            sched.step()

            msg = f"[epoch {epoch + 1}/{args.epochs}] train_loss={ep_loss / max(1, len(train_cached)):.4f}"
            if eval_cached:
                ev = evaluate_cached_head(head, eval_cached, device)
                score_key = ev["mrr@10"] + ev["macro_auroc"]
                if score_key > best_eval_score:
                    best_eval_score = score_key
                    best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
                msg += f" eval_bce={ev['bce']:.4f} hit@1={ev['hit@1']:.3f} hit@5={ev['hit@5']:.3f} mrr@10={ev['mrr@10']:.3f} auroc={ev['macro_auroc']:.3f}"
            print(msg)

        if best_state is not None:
            head.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        if eval_cached:
            after_eval = evaluate_cached_head(head, eval_cached, device)
            report["eval_after"] = after_eval
            print(f"[eval:after ] {json.dumps(after_eval)}")
    else:
        tok, model, layers = load_lfm3_text_backbone(args.model, device, dtype)
        lora_attached = attach_global_qk_lora(layers, rank=args.lora_rank, alpha=args.lora_alpha)
        train_params = list(head.parameters()) + [p for _, _, m in lora_attached for p in (m.lora_a, m.lora_b)]
        opt = torch.optim.AdamW(train_params, lr=args.lr, weight_decay=args.weight_decay)

        eval_cached_before = (
            _cache_qk_examples(model, layers, tok, eval_examples, device, args.max_seq_len, "eval_before")
            if eval_examples
            else []
        )
        if eval_cached_before:
            base_eval = evaluate_cached_head(baseline_head, eval_cached_before, device)
            report["eval_before"] = base_eval
            print(f"[eval:before] {json.dumps(base_eval)}")

        for epoch in range(args.epochs):
            ep_loss = 0.0
            n_tr = 0
            for ex in train_examples:
                prep = prepare_example_for_max_seq(tok, ex, max_seq_len=args.max_seq_len)
                if prep is None:
                    continue
                ids, c0, c1, q0, _q1, item_weights, hard_l, soft_l = prep
                input_ids = torch.tensor([ids], device=device, dtype=torch.long)
                attn_mass = extract_global_attn_mass_hf(model, layers, input_ids, c0, c1, q0, _q1, head.head_inv_temps())
                f_mean, f_max, f_sum, f_log = pool_item_attention_features(attn_mass, item_weights)
                logits = head.forward_from_pooled(f_mean, f_max, f_sum, f_log)
                hard_t = torch.tensor(hard_l, device=device, dtype=torch.float32)
                soft_t = torch.tensor(soft_l, device=device, dtype=torch.float32) if soft_l else None
                opt.zero_grad()
                loss, _ = compute_spotlight_loss(
                    logits, hard_t, soft_t, alpha=args.alpha, beta_rank=args.beta_rank, pos_weight_cap=args.pos_weight_cap
                )
                loss.backward()
                opt.step()
                ep_loss += float(loss.detach())
                n_tr += 1
            msg = f"[epoch {epoch + 1}/{args.epochs}] train_loss={ep_loss / max(1, n_tr):.4f}"
            if eval_examples:
                eval_cached_now = _cache_qk_examples(model, layers, tok, eval_examples, device, args.max_seq_len, "eval")
                ev = evaluate_cached_head(head, eval_cached_now, device)
                report["eval_after"] = ev
                msg += f" eval_bce={ev['bce']:.4f} hit@1={ev['hit@1']:.3f} hit@5={ev['hit@5']:.3f} mrr@10={ev['mrr@10']:.3f} auroc={ev['macro_auroc']:.3f}"
            print(msg)

        if args.merge_lora_out and lora_attached:
            merged: dict[str, torch.Tensor] = {}
            for li, pname, mod in lora_attached:
                merged[f"model.layers.{li}.self_attn.{pname}.weight"] = mod.merged_weight()
            save_safetensors_f32(Path(args.merge_lora_out) / "lora_qk_merged.safetensors", merged)

    saved = head.save_safetensors(args.out)
    size_kb = saved.stat().st_size / 1024.0
    report["saved_path"] = str(saved)
    report["saved_bytes"] = saved.stat().st_size
    print(f"[saved] {saved} ({size_kb:.1f} KiB)")
    if args.save_eval_json:
        p_eval = Path(args.save_eval_json)
        p_eval.parent.mkdir(parents=True, exist_ok=True)
        p_eval.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[eval_json] {p_eval}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
