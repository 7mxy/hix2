"""Pack local FITQ2 target and DSpine2 b8 weights for native TP4 inference."""

import argparse
import json
import math
import struct
import sys
from pathlib import Path

import torch
from safetensors import safe_open

H, R, VOCAB = 5120, 64, 129280
CHUNK = 12 * 1024 * 1024
EPS = 1e-20


def write(path, tensor):
    tensor.detach().contiguous().numpy().tofile(path)


def e8m0(s):
    return torch.exp2(s.view(torch.uint8).float() - 127.0)


def deq_fp8(w, s):
    bn, bk = w.shape[0] // s.shape[0], w.shape[1] // s.shape[1]
    return w.float() * e8m0(s).repeat_interleave(bn, 0).repeat_interleave(bk, 1)


def unrotate(model, k):
    head = k == "head.weight"
    f = safe_open(
        str(model / f"model-0000{1 + head}-of-00054.safetensors"),
        framework="pt",
        device="cpu",
    )
    q = f.get_tensor(k + ".q")
    s = f.get_tensor(k + (".s_row" if head else ".scales")).float()
    if head:
        bits = f.get_tensor("HEAD.in.lm_head.signs").long()
        sign = 1.0 - 2.0 * ((bits[:, None] >> torch.arange(32)) & 1).flatten().float()
        h = torch.ones((1, 1))
        for _ in range(7):
            h = torch.kron(h, torch.tensor([[1.0, 1.0], [1.0, -1.0]]))
        h /= math.sqrt(128)
    result = torch.empty_like(q, dtype=torch.float16)
    for start in range(0, len(s), 2048):
        r = slice(start, start + 2048)
        x = (q[r].float() - 128) * s[r, None]
        if head:
            x = (x.view(-1, 128) @ h).view(-1, 5120) * sign
        result[r] = x.half()
    return result


def compressed_rope(conf, n):
    # DSpark uses plain window RoPE. DSpine2 always uses the compressed target basis.
    y = conf["rope_scaling"]
    theta = conf["compress_rope_theta"]
    original = y["original_max_position_embeddings"]

    def edge(beta):
        return R * math.log(original / (beta * 2 * math.pi)) / (2 * math.log(theta))

    lo = max(0, math.floor(edge(y["beta_fast"])))
    hi = min(R - 1, math.ceil(edge(y["beta_slow"])))
    assert hi > lo
    keep = 1 - ((torch.arange(R // 2, dtype=torch.float32) - lo) / (hi - lo)).clamp(
        0, 1
    )
    freq = 1 / (theta ** (torch.arange(0, R, 2, dtype=torch.float32) / R))
    freq = freq / y["factor"] * (1 - keep) + freq * keep
    phase = torch.outer(torch.arange(n), freq)
    return torch.polar(torch.ones_like(phase), phase)


@torch.inference_mode()
def pack(model, draft, dest, prompt):
    if not 4096 <= prompt <= 131072 or prompt % 2:
        raise ValueError("Expected an even prompt length between 4096 and 131072")
    if sys.byteorder != "little":
        raise ValueError("Little-endian host required")
    conf = json.loads((draft / "config.json").read_bytes())["text_config"]
    src = {
        k: f
        for p in sorted(draft.glob("model-*.safetensors"))
        for f in [safe_open(str(p), framework="pt", device="cpu")]
        for k in f.keys()  # noqa: SIM118
    }
    dest.mkdir(mode=0o700)

    def put(key, x, dtype=None):
        if dtype is None:
            dtype = (
                torch.float16
                if x.ndim >= 2 and x.numel() >= 262144 and not key.startswith("hc_")
                else torch.float32
            )
        t = x.to(dtype).contiguous().view(-1)
        for i, z in enumerate(t.split(CHUNK)):
            if z.is_floating_point() and not torch.isfinite(z).all():
                raise ValueError(f"Nonfinite values in {key}")
            write(dest / f"{key}.{i}", z)

    def raw(key):
        return src[key].get_tensor(key)

    def weight(key):
        w = raw(key)
        if w.dtype == torch.float8_e4m3fn:
            w = deq_fp8(w, raw(key.removesuffix("weight") + "scale"))
        return w.float()

    emb = unrotate(model, "embed.weight")
    head = unrotate(model, "head.weight")
    if emb.shape != (VOCAB, H) or head.shape != emb.shape:
        raise ValueError("Unexpected target vocabulary or hidden size")
    put("norm", weight("mtp.2.norm.weight"))
    with safe_open(
        str(model / "model-00001-of-00054.safetensors"), framework="pt", device="cpu"
    ) as f:
        put("tnorm", f.get_tensor("norm.weight"))
    put("mask", emb[conf["dspark_noise_token_id"]])
    for i in range(3):
        print(f"Packing stage {i}", flush=True)
        pre = f"mtp.{i}."
        for name in [
            "hc_attn_fn",
            "hc_attn_scale",
            "hc_attn_base",
            "hc_ffn_fn",
            "hc_ffn_scale",
            "hc_ffn_base",
        ]:
            put(name + str(i), weight(pre + name))
        for name in [
            "ffn_norm",
            "attn_norm",
            "attn.wq_a",
            "attn.wq_b",
            "attn.wkv",
            "attn.wo_a",
            "attn.wo_b",
            "attn.kv_norm",
            "attn.q_norm",
            "attn.swa_wkv",
            "attn.swa_in_norm",
            "attn.swa_kv_norm",
        ]:
            put(name.split(".")[-1] + str(i), weight(pre + name + ".weight"))
        for key, name in [
            ("sink", "attn.attn_sink"),
            ("swa_gate", "attn.swa_gate"),
            ("gate_w", "ffn.gate.weight"),
            ("gate_b", "ffn.gate.bias"),
        ]:
            put(key + str(i), weight(pre + name))
        for name in ("w1", "w2", "w3"):
            put(
                "sh_" + name + str(i),
                weight(pre + "ffn.shared_experts." + name + ".weight"),
            )
            for suffix in ("weight", "scale"):
                experts = [
                    raw(f"{pre}ffn.experts.{j}.{name}.{suffix}").view(torch.uint8)
                    for j in range(128)
                ]
                put(name + suffix + str(i), torch.stack(experts), torch.uint8)
    fuse = "mtp.0.mtp_fusion."
    ctx = "mtp.0.ctx_slot_init."
    put("mask_gate", weight(fuse + "gate"))
    put("fuse", weight(fuse + "eh_proj.weight"))
    put("ctx_down", weight(ctx + "down.weight"))
    put("ctx_up", torch.stack([weight(ctx + f"up.{i}.weight") for i in range(7)]))
    put("slot", weight("mtp.0.slot_conv.slot_embed").T)
    for key in ("enorm", "hnorm"):
        put(
            key,
            torch.stack([weight(prefix + key + ".weight") for prefix in (fuse, ctx)]),
        )
    bridge = "selected_prefix_bridge."
    idx = raw(bridge + "core_ids").long().flatten()
    if idx.numel() != 8192 or idx.min() < 0 or idx.max() >= VOCAB:
        raise ValueError("Invalid bridge vocabulary")
    put("core", idx, torch.int32)
    for prefix, label in [(bridge, ""), ("aux_hidden_fusion.", "aux")]:
        for key in sorted(src):
            if not key.startswith(prefix):
                continue
            name = key.removeprefix(prefix)
            if name.startswith(("core_ids", "tail_")):
                continue
            name = (
                name.removeprefix("fp32_controls.")
                .removesuffix(".weight")
                .replace(".", "")
            )
            w = weight(key)
            if key.startswith(bridge + "fp32_controls."):
                # Reproduce the reference's padded FP32 reduction for folded controls.
                w = w.unsqueeze(0).expand(16, *w.shape).contiguous().mean(dim=0)
            put(label + name, w)
    put("scale", weight(bridge + "fp32_controls.tail_scales")[1])
    put("hn", weight(bridge + "tail_h_norm.weight"))
    norm = weight(bridge + "tail_embed_norm.weight")
    put("en", norm)
    tail = {
        name: weight(bridge + f"tail_{name}_proj.weight").half()
        for name in ("gate", "up", "down")
    }
    for name, w in tail.items():
        put(name, w, torch.float16)
    for name, w in [("head", head), ("embed", emb)]:
        put(name, w, torch.float16)
        put("core" + name, w[idx], torch.float16)
    put(
        "livefreq",
        torch.view_as_real(compressed_rope(conf, prompt + 528)[prompt - 128 :]),
        torch.float32,
    )
    (dest / "prompt_length.pending").write_bytes(struct.pack("<I", prompt))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("draft", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--prompt-length", type=int, required=True)
    args = parser.parse_args()
    pack(args.model, args.draft, args.dest, args.prompt_length)
