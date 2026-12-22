"""Unit & synthetic dry-run tests for `tools/train_spotlight_lfm3.py`."""

from __future__ import annotations

from pathlib import Path
import sys

import torch

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import train_spotlight_lfm3 as ts


SAMPLE_PATCH = """\
diff --git a/src/model/lfm3/loader.zig b/src/model/lfm3/loader.zig
--- a/src/model/lfm3/loader.zig
+++ b/src/model/lfm3/loader.zig
@@ -10,6 +10,7 @@ pub const TextPrefix = enum {
     model_language_model,
     model,
     flat,
+    language_model_model,
 };
 pub fn detectPrefix() void {
-    return old_prefix();
+    return new_prefix();
 }
"""


def test_parse_unified_diff_to_items() -> None:
    examples = ts.parse_unified_diff_to_items(
        SAMPLE_PATCH,
        query="Support language_model_model prefix in LFM3 loader",
        graded_neighbor_score=0.35,
        source_id="abc123",
    )
    assert len(examples) == 1
    ex = examples[0]
    assert ex.source_id == "abc123"
    assert len(ex.items) == len(ex.hard_labels)
    assert any("old_prefix()" in it and lbl == 1.0 for it, lbl in zip(ex.items, ex.hard_labels))
    assert any("flat" in it and lbl == 1.0 for it, lbl in zip(ex.items, ex.hard_labels))
    assert any(lbl == 0.0 for lbl in ex.hard_labels)


def test_extract_swe_examples_from_git_repo() -> None:
    repo_root = TOOLS_DIR.parent
    examples = ts.extract_swe_examples_from_git(repo_root, max_commits=5, max_items=64)
    assert len(examples) >= 1
    for ex in examples:
        assert ex.query
        assert len(ex.items) == len(ex.hard_labels)
        assert max(ex.hard_labels) >= 0.5


def test_load_jsonl_examples_distill_and_swe_patch(tmp_path: Path) -> None:
    p = tmp_path / "distill.jsonl"
    p.write_text(
        '{"id":"d1","query":"find needle","items":["a","needle","b"],"labels":[0,1,0],"soft_scores":[0.05,0.91,0.04]}\n'
        '{"instance_id":"s1","problem_statement":"fix bug","patch":"diff --git a/foo.py b/foo.py\\n--- a/foo.py\\n+++ b/foo.py\\n@@ -1,2 +1,2 @@\\n ctx\\n-old\\n+new\\n"}\n',
        encoding="utf-8",
    )
    examples = ts.load_jsonl_examples(p)
    assert len(examples) == 2
    assert examples[0].soft_scores == [0.05, 0.91, 0.04]
    assert examples[1].source_id == "s1"
    assert max(examples[1].hard_labels) == 1.0


def test_composite_loss_and_global_lora_only() -> None:
    layers = torch.nn.ModuleList()
    for _ in range(24):
        m = torch.nn.Module()
        attn = torch.nn.Module()
        attn.q_proj = torch.nn.Linear(16, 16, bias=False)
        attn.k_proj = torch.nn.Linear(16, 16, bias=False)
        attn.v_proj = torch.nn.Linear(16, 16, bias=False)
        m.self_attn = attn
        layers.append(m)
    for p in layers.parameters():
        p.requires_grad_(False)

    attached = ts.attach_global_qk_lora(layers, rank=4, alpha=8.0)
    assert len(attached) == len(ts.GLOBAL_ATTN_LAYERS) * 2
    for li in range(24):
        if li in ts.GLOBAL_ATTN_LAYERS:
            assert isinstance(layers[li].self_attn.q_proj, ts.GlobalQKLoRALinear)
            assert isinstance(layers[li].self_attn.k_proj, ts.GlobalQKLoRALinear)
            assert not isinstance(layers[li].self_attn.v_proj, ts.GlobalQKLoRALinear)
        else:
            assert not isinstance(layers[li].self_attn.q_proj, ts.GlobalQKLoRALinear)

    logits = torch.tensor([-2.0, 2.5, -1.5], dtype=torch.float32)
    hard = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32)
    soft = torch.tensor([0.05, 0.90, 0.05], dtype=torch.float32)
    loss, metrics = ts.compute_spotlight_loss(logits, hard, soft)
    assert loss.item() > 0.0
    assert metrics["bce_hard"] > 0.0 and metrics["bce_soft"] > 0.0


def test_synthetic_end_to_end_dry_run(tmp_path: Path) -> None:
    out_file = tmp_path / "spotlight_head.safetensors"
    res = ts.run_synthetic_dry_run(out_file, device=torch.device("cpu"), steps=120, lr=0.05, mlp_hidden=32)
    assert res["loss_decreased"], f"Expected loss decrease, got {res}"
    assert res["pos_prob"] > 0.70
    assert res["neg_max_prob"] < 0.30
    assert out_file.is_file()
    assert res["metadata"]["format"] == "hix2.spotlight_head.v1"
    assert res["tensor_keys"] == [
        "head_temps",
        "head_weights",
        "logit_bias",
        "logit_scale",
        "mlp_b1",
        "mlp_b2",
        "mlp_w1",
        "mlp_w2",
    ]
    tensors, _ = ts.load_safetensors_f32(out_file)
    assert tuple(tensors["head_weights"].shape) == (6, 16)
    assert tuple(tensors["head_temps"].shape) == (6, 16)
    assert tuple(tensors["mlp_w1"].shape) == (32, 384)
    assert tuple(tensors["mlp_w2"].shape) == (1, 32)


def test_eval_metrics_and_auroc() -> None:
    assert abs(ts._binary_auroc([0.9, 0.8, 0.2, 0.1], [1.0, 1.0, 0.0, 0.0]) - 1.0) < 1e-6
    assert abs(ts._binary_auroc([0.1, 0.2, 0.8, 0.9], [1.0, 1.0, 0.0, 0.0]) - 0.0) < 1e-6
    assert abs(ts._binary_auroc([0.5, 0.5, 0.5, 0.5], [1.0, 0.0, 1.0, 0.0]) - 0.5) < 1e-6

    m = ts.score_examples_metrics(
        [
            (torch.tensor([-3.0, 4.0, -2.0, -1.0]), torch.tensor([0.0, 1.0, 0.0, 0.0])),
            (torch.tensor([-1.0, 1.0, 2.0, -3.0]), torch.tensor([0.0, 1.0, 0.0, 0.0])),
        ]
    )
    assert m["n_examples"] == 2.0
    assert abs(m["hit@1"] - 0.5) < 1e-6
    assert abs(m["hit@3"] - 1.0) < 1e-6
    assert abs(m["mrr@10"] - 0.75) < 1e-6
    assert abs(m["macro_auroc"] - (1.0 + 2.0 / 3.0) / 2.0) < 1e-5


def test_compute_attn_mass_from_qk_causal_and_temp_grad() -> None:
    q = torch.randn((6, 16, 3, 128), dtype=torch.float32)
    k = torch.randn((6, 4, 12, 128), dtype=torch.float32)
    inv_t = torch.ones((6, 16), dtype=torch.float32, requires_grad=True)
    mass = ts.compute_attn_mass_from_qk(q, k, ctx_t0=2, ctx_t1=8, q_t0=9, head_inv_temps=inv_t)
    assert tuple(mass.shape) == (96, 6)
    assert torch.all(mass >= 0.0)
    assert torch.all(mass.sum(dim=-1) <= 1.0 + 1e-5)
    loss = mass[:, 1].sum()
    loss.backward()
    assert inv_t.grad is not None and inv_t.grad.abs().sum().item() > 0.0


def test_build_prompt_bounds_probe_span_excluding_suffix() -> None:
    class CharTok:
        def __call__(self, text: str, return_offsets_mapping: bool = True, add_special_tokens: bool = False):
            # 1 char = 1 token to verify exact probe slice boundaries without HF network access
            return {
                "input_ids": [ord(c) for c in text],
                "offset_mapping": [(i, i + 1) for i in range(len(text))],
            }

    tok = CharTok()
    ids, c0, c1, q0, q1, iw = ts.build_prompt_and_item_weights(tok, ["alpha", "beta"], "find beta")
    probe_slice = "".join(chr(t) for t in ids[q0:q1])
    assert probe_slice == "find beta"
    assert q1 < len(ids)
    assert len(iw) == 2 and iw[0] and iw[1]
