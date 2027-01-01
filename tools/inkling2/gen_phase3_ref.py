#!/usr/bin/env python3
"""Generate PyTorch eager reference outputs for hix2 Phase 3 (HIX2P3R2).

Mirrors gen_phase2_ref.py exact 48-visit Inkling-2-Mini weights (SEED_BASE = 0x5048_3200_0000_0000).
Runs two deterministic traces on the 64-token prompt (prompt[i] = 42 + (i * 7) % 1000, FP16 KV):
  - Trace A (A8 prefill + A16 decode handoff):
      * Record 0: pos=63 with dynamic per-row INT8 activations & INT8 codebooks (matches hix2_moe_prefill_a8_v8)
      * Record 1: pos=64 decode handoff using FP16xHI2 weights on the A8-populated KV/conv cache
  - Trace B (Unquantized FP16 MoE quality reference):
      * Record 2: pos=63 with unquantized FP16xHI2 MoE weights

Writes HIX2P3R2 (28-byte header + 3 records):
  - magic: b"HIX2P3R2" (8B)
  - prompt_len (u32=64), vocab_size (u32=4096), hidden_size (u32=2304), num_taps (u32=4), num_records (u32=3)
  - per record:
      in_token_id (u32), out_token_id (u32),
      logits[vocab_size] (f32), taps_bf16[num_taps * hidden_size] (u16)
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from gen_phase2_ref import (
    AUX_TAP_VISITS,
    D,
    D_REL,
    EXPERT_MOD,
    GATE_CAP,
    GATE_RANK,
    GAUSS_LM_2,
    GAUSS_LM_3,
    GAUSS_LM_4,
    H,
    H128,
    HASH_MUL,
    INTER,
    KV_CH,
    LOOP_END,
    LOOP_PASSES,
    LOOP_START,
    N_EXPERTS,
    N_PER_BLOCK,
    NH,
    NKV,
    NUM_LAYERS,
    Q_CH,
    QK_CLIP,
    REL_CLIP,
    REL_EXTENT,
    ROUTE_SCALE,
    SEED_BASE,
    SEED_COL,
    SOFTCAP,
    TOP_K,
    UP_CAP,
    VOCAB_SIZE,
    WINDOW,
    attn_res,
    det_f16,
    det_f32,
    f32_to_bf16_u16,
    fwht128_col,
    l2_clip,
    log_scale,
    msg_gate,
    rms_norm_f16,
    sconv_decode,
    splitmix64_vec,
    unweighted_rms_norm,
)

PROMPT_LEN = 64
TOTAL_STEPS = PROMPT_LEN + 1


def dequant_hi2_expert_pair(
    rows: int, cols: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (w_fp16, rscale_fp, w_i8, rscale_i8, cscale) matching hi2_repack.zig."""
    r_idx = np.arange(rows)
    mod7 = (r_idx + (seed & 0xFF)) % 7
    nbits = np.where(mod7 < 4, 3, np.where(mod7 < 6, 4, 2))
    rs = torch.tensor(1.0 / 64.0, dtype=torch.float32) + det_f32(seed + 11, rows, 1.0 / 4096.0, (rows,))
    rscale_fp = rs.to(torch.float16).float()
    cs = torch.tensor(1.0, dtype=torch.float32) + det_f32(seed + 23, cols, 1.0 / 1024.0, (cols,))
    cscale = cs.to(torch.float16)

    cbs_fp = {2: GAUSS_LM_2, 3: GAUSS_LM_3, 4: GAUSS_LM_4}
    cbs_i8 = {}
    cb_scales = {}
    for nb, cb in cbs_fp.items():
        cf = cb.float()
        max_abs = float(cf.abs().max().item())
        cbs_i8[nb] = torch.round((cf / max_abs) * 127.0).clamp(-127.0, 127.0)
        cb_scales[nb] = max_abs / 127.0

    w_fp = torch.empty(rows, cols, dtype=torch.float32)
    w_i8 = torch.empty(rows, cols, dtype=torch.float32)
    nb_scale = torch.empty(rows, dtype=torch.float32)
    for r in range(rows):
        nb = int(nbits[r])
        mask = (1 << nb) - 1
        u = splitmix64_vec(seed + r * 131, cols)
        codes = torch.from_numpy((u & np.uint64(mask)).astype(np.int64))
        w_fp[r] = cbs_fp[nb][codes].float()
        w_i8[r] = cbs_i8[nb][codes]
        nb_scale[r] = cb_scales[nb]

    rscale_i8 = rscale_fp * nb_scale
    return w_fp, rscale_fp, w_i8, rscale_i8, cscale


def fwht128_col_i8(x: torch.Tensor, col_scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact match to hix2_moe_fwht_i8_prefill: inv_col_scale(f16) -> FWHT128 in FP32 -> per-row INT8."""
    M, K = x.shape
    cidx = np.arange(K, dtype=np.uint32)
    h = (np.uint32(SEED_COL) ^ cidx) * np.uint32(HASH_MUL)
    sgn = torch.from_numpy(np.where((h & np.uint32(0x80000000)) != 0, -1.0, 1.0).astype(np.float32))
    cs_f = col_scale.float()
    ics = torch.where(cs_f == 0.0, torch.zeros_like(cs_f), (1.0 / col_scale.double()).to(torch.float16).float())
    xt = (x.float() * ics) * sgn
    rot = (xt.view(M, K // 128, 128) @ H128.T).view(M, K)
    am = rot.abs().amax(dim=-1, keepdim=True)
    inv = torch.where(am > 0.0, 127.0 / am, torch.zeros_like(am))
    q = torch.round(rot * inv).clamp(-127.0, 127.0)
    sc = am / 127.0
    return q, sc


def build_model():
    embed_table = det_f16(SEED_BASE + 1, VOCAB_SIZE * H, 1.0 / 128.0, (VOCAB_SIZE, H))
    embed_norm_w = (1.0 + det_f32(SEED_BASE + 2, H, 1.0 / 512.0, (H,))).float()
    final_ar_q = det_f32(SEED_BASE + 3, H, 1.0 / 256.0, (1, H)).float()
    final_norm_w = (1.0 + det_f32(SEED_BASE + 4, H, 1.0 / 512.0, (H,))).float()
    lm_head_w = det_f16(SEED_BASE + 5, VOCAB_SIZE * H, 1.0 / 256.0, (VOCAB_SIZE, H)).float()

    experts = [
        (
            dequant_hi2_expert_pair(2 * INTER, H, SEED_BASE + 0x10_0000 + e * 101),
            dequant_hi2_expert_pair(H, INTER, SEED_BASE + 0x20_0000 + e * 107),
        )
        for e in range(EXPERT_MOD)
    ]

    msg_queries = [
        det_f32(SEED_BASE + 0x200_0000 + j * 17, 4 * H, 1.0 / 256.0, (4, H)).float()
        for j in range(LOOP_END - LOOP_START)
    ]

    layers = []
    for l in range(NUM_LAYERS):
        lseed = SEED_BASE + 0x100_0000 + l * 0x1000
        is_sliding = ((l + 1) % N_PER_BLOCK) != 0
        is_boundary = (l % N_PER_BLOCK) == 0
        is_loop = LOOP_START <= l < LOOP_END
        g_ar = 1 if is_sliding else 3
        rb = det_f32(lseed + 36, N_EXPERTS, 1.0 / 256.0, (N_EXPERTS,)).float()
        for e in range(N_EXPERTS):
            if ((e - l * 5) & 127) < 8:
                rb[e] += 2.0

        lay = {
            "is_sliding": is_sliding,
            "is_boundary": is_boundary,
            "is_loop": is_loop,
            "attn_ar_q": det_f32(lseed + 9, g_ar * H, 1.0 / 256.0, (g_ar, H)).float(),
            "mlp_ar_q": det_f32(lseed + 10, H, 1.0 / 256.0, (1, H)).float(),
            "attn_norm_w": (1.0 + det_f32(lseed + 17, g_ar * H, 1.0 / 512.0, (g_ar, H))).float(),
            "post_attn_norm_w": (1.0 + det_f32(lseed + 18, H, 1.0 / 512.0, (H,))).float(),
            "w_q": det_f16(lseed + 19, Q_CH * H, 1.0 / 4096.0, (Q_CH, H)).float(),
            "w_k": det_f16(lseed + 20, KV_CH * H, 1.0 / 4096.0, (KV_CH, H)).float(),
            "w_v": det_f16(lseed + 21, KV_CH * H, 1.0 / 4096.0, (KV_CH, H)).float(),
            "w_gate": det_f16(lseed + 22, Q_CH * H, 1.0 / 4096.0, (Q_CH, H)).float(),
            "w_rel": det_f16(lseed + 23, NH * D_REL * H, 1.0 / 4096.0, (NH * D_REL, H)).float(),
            "w_sink": det_f16(lseed + 24, NH * H, 1.0 / 4096.0, (NH, H)).float(),
            "w_o": det_f16(lseed + 25, H * Q_CH, 1.0 / 4096.0, (H, Q_CH)).float(),
            "q_scale": (1.0 + det_f32(lseed + 28, Q_CH, 1.0 / 512.0, (NH, D))).float(),
            "rel_scale": (1.0 + det_f32(lseed + 29, NH * D_REL, 1.0 / 512.0, (NH, D_REL))).float(),
            "rel_proj_t": det_f16(lseed + 30, REL_EXTENT * D_REL, 1.0 / 512.0, (REL_EXTENT, D_REL)).float(),
            "k_conv_w": det_f32(lseed + 31, 4 * KV_CH, 1.0 / 256.0, (KV_CH, 4) if is_sliding else (4, KV_CH)).float(),
            "v_conv_w": det_f32(lseed + 32, 4 * KV_CH, 1.0 / 256.0, (KV_CH, 4) if is_sliding else (4, KV_CH)).float(),
            "post_attn_conv_w": det_f32(lseed + 33, 4 * H, 1.0 / 256.0, (H, 4)).float(),
            "post_mlp_conv_w": det_f32(lseed + 34, 4 * H, 1.0 / 256.0, (H, 4)).float(),
            "w_router": det_f32(lseed + 35, N_EXPERTS * H, 1.0 / 2048.0, (N_EXPERTS, H)).float(),
            "router_bias": rb,
        }
        if not is_sliding:
            lay["w_dyn_k"] = det_f16(lseed + 26, NKV * 4 * H, 1.0 / 4096.0, (NKV * 4, H)).float()
            lay["w_dyn_v"] = det_f16(lseed + 27, NKV * 4 * H, 1.0 / 4096.0, (NKV * 4, H)).float()
        if is_loop:
            lay["qkv_msg_wd"] = det_f16(lseed + 11, 3 * GATE_RANK * 2 * H, 1.0 / 4096.0, (3, GATE_RANK, 2 * H)).float()
            lay["qkv_msg_wf"] = det_f32(lseed + 12, 3 * H * GATE_RANK, 1.0 / 512.0, (3, H, GATE_RANK)).float()
            lay["qkv_msg_wg"] = det_f32(lseed + 13, 3 * H * GATE_RANK, 1.0 / 512.0, (3, H, GATE_RANK)).float()
            lay["mlp_msg_wd"] = det_f16(lseed + 14, GATE_RANK * 2 * H, 1.0 / 4096.0, (GATE_RANK, 2 * H)).float()
            lay["mlp_msg_wf"] = det_f32(lseed + 15, H * GATE_RANK, 1.0 / 512.0, (H, GATE_RANK)).float()
            lay["mlp_msg_wg"] = det_f32(lseed + 16, H * GATE_RANK, 1.0 / 512.0, (H, GATE_RANK)).float()
        layers.append(lay)

    schedule: list[tuple[int, int, bool]] = []
    for l in range(LOOP_START):
        schedule.append((l, 0, False))
    for p in range(LOOP_PASSES):
        for l in range(LOOP_START, LOOP_END):
            schedule.append((l, p, p > 0))
    for l in range(LOOP_END, NUM_LAYERS):
        schedule.append((l, 0, False))
    assert len(schedule) == 48
    return embed_table, embed_norm_w, final_ar_q, final_norm_w, lm_head_w, experts, msg_queries, layers, schedule


def run_trace(model, prompt_tokens: list[int], use_a8_prefill: bool, n_steps: int):
    embed_table, embed_norm_w, final_ar_q, final_norm_w, lm_head_w, experts, msg_queries, layers, schedule = model
    kv_caches = [torch.zeros((n_steps, NKV, 2, D), dtype=torch.float16) for _ in range(48)]
    k_states = [torch.zeros((3, KV_CH), dtype=torch.float32) for _ in range(48)]
    v_states = [torch.zeros((3, KV_CH), dtype=torch.float32) for _ in range(48)]
    attn_states = [torch.zeros((3, H), dtype=torch.float32) for _ in range(48)]
    mlp_states = [torch.zeros((3, H), dtype=torch.float32) for _ in range(48)]

    groups = NH // NKV
    records = []
    decode_tok = 0

    with torch.no_grad():
        for seq_pos in range(n_steps):
            is_prefill_step = seq_pos < PROMPT_LEN
            step_a8 = use_a8_prefill and is_prefill_step
            cur_token = prompt_tokens[seq_pos] if is_prefill_step else decode_tok
            hidden = unweighted_rms_norm(embed_table[cur_token].float()) * embed_norm_w
            block_states: list[torch.Tensor] = []
            pre_hidden: torch.Tensor | None = None
            n_pre = 0
            prev_blocks: list[torch.Tensor] = []
            prev_hidden: torch.Tensor | None = None
            taps = [np.zeros(H, dtype=np.uint16) for _ in range(4)]

            for v, (l_idx, _p_idx, has_msgs) in enumerate(schedule):
                lay = layers[l_idx]
                if v == LOOP_START:
                    n_pre = len(block_states)
                    pre_hidden = hidden.clone()
                if has_msgs and l_idx == LOOP_START:
                    prev_blocks = [b.clone() for b in block_states[n_pre + 1 :]]
                    prev_hidden = hidden.clone()
                    block_states = block_states[:n_pre]
                    hidden = pre_hidden.clone()

                if v in AUX_TAP_VISITS and seq_pos >= PROMPT_LEN - 1:
                    taps[AUX_TAP_VISITS[v]] = f32_to_bf16_u16(hidden)

                msgs = None
                if has_msgs:
                    msgs = attn_res(prev_blocks, prev_hidden, msg_queries[l_idx - LOOP_START])

                if l_idx == 0:
                    hq = hk = hv = rms_norm_f16(hidden, lay["attn_norm_w"][0])
                elif not lay["is_sliding"]:
                    ar = attn_res(block_states, hidden, lay["attn_ar_q"])
                    if has_msgs:
                        qh = msg_gate(ar[0], msgs[0], lay["qkv_msg_wd"][0], lay["qkv_msg_wf"][0], lay["qkv_msg_wg"][0])
                        kh = msg_gate(ar[1], msgs[1], lay["qkv_msg_wd"][1], lay["qkv_msg_wf"][1], lay["qkv_msg_wg"][1])
                        vh = msg_gate(ar[2], msgs[2], lay["qkv_msg_wd"][2], lay["qkv_msg_wf"][2], lay["qkv_msg_wg"][2])
                    else:
                        qh, kh, vh = ar[0], ar[1], ar[2]
                    hq = rms_norm_f16(qh, lay["attn_norm_w"][0])
                    hk = rms_norm_f16(kh, lay["attn_norm_w"][1])
                    hv = rms_norm_f16(vh, lay["attn_norm_w"][2])
                else:
                    h_in = attn_res(block_states, hidden, lay["attn_ar_q"])[0]
                    if has_msgs:
                        hq = rms_norm_f16(msg_gate(h_in, msgs[0], lay["qkv_msg_wd"][0], lay["qkv_msg_wf"][0], lay["qkv_msg_wg"][0]), lay["attn_norm_w"][0])
                        hk = rms_norm_f16(msg_gate(h_in, msgs[1], lay["qkv_msg_wd"][1], lay["qkv_msg_wf"][1], lay["qkv_msg_wg"][1]), lay["attn_norm_w"][0])
                        hv = rms_norm_f16(msg_gate(h_in, msgs[2], lay["qkv_msg_wd"][2], lay["qkv_msg_wf"][2], lay["qkv_msg_wg"][2]), lay["attn_norm_w"][0])
                    else:
                        hq = hk = hv = rms_norm_f16(h_in, lay["attn_norm_w"][0])

                q_raw = F.linear(hq.float(), lay["w_q"]).to(torch.float16).view(NH, D)
                k_raw = F.linear(hk.float(), lay["w_k"]).to(torch.float16)
                v_raw = F.linear(hv.float(), lay["w_v"]).to(torch.float16)
                gate_raw = F.linear(hq.float(), lay["w_gate"]).to(torch.float16).view(NH, D)
                rel_raw = F.linear(hq.float(), lay["w_rel"]).to(torch.float16).view(NH, D_REL)
                sinks = F.linear(hq.float(), lay["w_sink"])

                dyn_k = F.linear(hk.float(), lay["w_dyn_k"]).view(NKV, 4) if not lay["is_sliding"] else None
                dyn_v = F.linear(hv.float(), lay["w_dyn_v"]).view(NKV, 4) if not lay["is_sliding"] else None

                k_c = sconv_decode(k_raw, k_states[v], lay["k_conv_w"], dyn_k, not lay["is_sliding"], seq_pos, NKV).view(NKV, D)
                v_c = sconv_decode(v_raw, v_states[v], lay["v_conv_w"], dyn_v, not lay["is_sliding"], seq_pos, NKV).view(NKV, D)
                kv_caches[v][seq_pos, :, 0, :] = l2_clip(k_c, QK_CLIP)
                kv_caches[v][seq_pos, :, 1, :] = unweighted_rms_norm(v_c).to(torch.float16)

                qt = l2_clip(q_raw.float() * lay["q_scale"], QK_CLIP)
                rt = l2_clip(rel_raw.float() * lay["rel_scale"], REL_CLIP)
                if not lay["is_sliding"]:
                    qt = log_scale(qt, seq_pos)
                    rt = log_scale(rt, seq_pos)
                lo = max(0, seq_pos - WINDOW + 1) if lay["is_sliding"] else 0
                kk = kv_caches[v][lo : seq_pos + 1, :, 0, :].repeat_interleave(groups, dim=1).float()
                vv = kv_caches[v][lo : seq_pos + 1, :, 1, :].repeat_interleave(groups, dim=1).float()
                sc = torch.einsum("hd,lhd->hl", qt.float(), kk) * (D ** -0.5)
                dist = torch.arange(seq_pos - lo, -1, -1)
                rb_all = torch.einsum("hd,rd->hr", rt.float(), lay["rel_proj_t"])
                mask_r = dist < REL_EXTENT
                if mask_r.any():
                    sc[:, mask_r] += rb_all[:, dist[mask_r]]
                logits_a = torch.cat([sc, sinks[:, None]], dim=-1)
                probs = torch.softmax(logits_a, dim=-1)[..., :-1]
                attn_v = torch.einsum("hl,lhd->hd", probs, vv)
                attn_out = (attn_v * torch.sigmoid(gate_raw.float())).to(torch.float16).reshape(Q_CH)

                o_out = F.linear(attn_out.float(), lay["w_o"]).to(torch.float16)
                post_attn = sconv_decode(o_out, attn_states[v], lay["post_attn_conv_w"], None, False, seq_pos)
                if lay["is_boundary"]:
                    block_states.append(hidden.clone())
                    residual = post_attn
                else:
                    residual = hidden + post_attn

                mlp_ar = attn_res(block_states, residual, lay["mlp_ar_q"])[0]
                if has_msgs:
                    mlp_ar = msg_gate(mlp_ar, msgs[3], lay["mlp_msg_wd"], lay["mlp_msg_wf"], lay["mlp_msg_wg"])
                ln2 = rms_norm_f16(mlp_ar, lay["post_attn_norm_w"])

                r_scores = torch.sigmoid(F.linear(ln2.float(), lay["w_router"]))
                ids = torch.topk(r_scores + lay["router_bias"], TOP_K, dim=-1, sorted=True).indices
                wts = r_scores[ids]
                wts = (wts / (wts.sum() + 1e-20)) * ROUTE_SCALE

                moe_acc = torch.zeros(H, dtype=torch.float32)
                ln2_2d = ln2.unsqueeze(0)
                for k_idx in range(TOP_K):
                    eid = int(ids[k_idx].item()) % EXPERT_MOD
                    (w13_fp, rs13_fp, w13_i8, rs13_i8, cs13), (w2_fp, rs2_fp, w2_i8, rs2_i8, cs2) = experts[eid]
                    if step_a8:
                        xq, xsc = fwht128_col_i8(ln2_2d, cs13)
                        gu = (F.linear(xq, w13_i8) * (rs13_i8 * xsc)).to(torch.float16)
                        g, u = gu[:, :INTER].float(), gu[:, INTER:].float()
                        swi = ((torch.tanh(g / GATE_CAP) * GATE_CAP) * torch.sigmoid(g) * (torch.tanh(u / UP_CAP) * UP_CAP)).to(torch.float16)
                        sq, ssc = fwht128_col_i8(swi, cs2)
                        e_out = (F.linear(sq, w2_i8) * (rs2_i8 * ssc)).to(torch.float16)[0]
                    else:
                        x_r = fwht128_col(ln2_2d, cs13)
                        gu = (F.linear(x_r.float(), w13_fp) * rs13_fp).to(torch.float16)
                        g, u = gu[:, :INTER].float(), gu[:, INTER:].float()
                        swi = ((torch.tanh(g / GATE_CAP) * GATE_CAP) * torch.sigmoid(g) * (torch.tanh(u / UP_CAP) * UP_CAP)).to(torch.float16)
                        s_r = fwht128_col(swi, cs2)
                        e_out = (F.linear(s_r.float(), w2_fp) * rs2_fp).to(torch.float16)[0]
                    moe_acc += float(wts[k_idx].item()) * e_out.float()

                post_mlp = sconv_decode(moe_acc, mlp_states[v], lay["post_mlp_conv_w"], None, False, seq_pos)
                hidden = residual + post_mlp

            if seq_pos >= PROMPT_LEN - 1:
                final_ar = attn_res(block_states, hidden, final_ar_q)[0]
                final_f32 = unweighted_rms_norm(final_ar) * final_norm_w
                taps[3] = f32_to_bf16_u16(final_f32)
                hq_final = final_f32.to(torch.float16)
                raw_logits = F.linear(hq_final.float(), lm_head_w)
                logits = (torch.tanh(raw_logits / SOFTCAP) * SOFTCAP).numpy().astype(np.float32)
                out_token = int(np.argmax(logits))
                taps_arr = np.concatenate(taps).astype(np.uint16)
                records.append((cur_token, out_token, logits, taps_arr))
                tag = ("a8_prefill" if use_a8_prefill else "fp16_prefill") if is_prefill_step else "a8_decode_handoff"
                print(f"[gen_phase3_ref] {tag} pos={seq_pos} in_tok={cur_token} out_tok={out_token} max_logit={logits.max():.4f}")
                if seq_pos == PROMPT_LEN - 1:
                    decode_tok = out_token
    return records


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.set_num_threads(4)
    print("[gen_phase3_ref] synthesizing deterministic 24-layer / 16-expert Inkling-2-Mini weights...")
    model = build_model()
    prompt_tokens = [42 + (i * 7) % 1000 for i in range(PROMPT_LEN)]

    rec_a8 = run_trace(model, prompt_tokens, use_a8_prefill=True, n_steps=TOTAL_STEPS)
    rec_fp = run_trace(model, prompt_tokens, use_a8_prefill=False, n_steps=PROMPT_LEN)
    records = [rec_a8[0], rec_a8[1], rec_fp[0]]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(b"HIX2P3R2")
        f.write(struct.pack("<IIIII", PROMPT_LEN, VOCAB_SIZE, H, 4, len(records)))
        for in_tok, out_tok, logits, taps_arr in records:
            f.write(struct.pack("<II", in_tok, out_tok))
            f.write(logits.tobytes())
            f.write(taps_arr.tobytes())
    print(f"[gen_phase3_ref] wrote {out_path} ({len(records)} records, HIX2P3R2)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
