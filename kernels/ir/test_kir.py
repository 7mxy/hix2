#!/usr/bin/env python3
"""Unit tests for HIX2-KIR IR, resource planner, cache policy, and deterministic emitter."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

IR_DIR = Path(__file__).resolve().parent
KERNELS_DIR = IR_DIR.parent
for _p in (str(IR_DIR), str(KERNELS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import autotune
import check_isa
import verify_isa
from emit import (
    DENSE_GEMM_PROBLEMS,
    REPO_ROOT,
    emit_arch_spec_h,
    emit_arch_spec_zig,
    emit_check_isa_manifest,
    emit_dense_gemm_hip,
    write_or_check,
)
from ir import EpilogueDAG, EpilogueOp, QuantDecoderSpec, TileProblem
from planner import (
    calc_wave32_occupancy,
    load_targets,
    plan_cache_policy,
    solve_schedule,
)


class TestKirTargetsAndPlanner(unittest.TestCase):
    def setUp(self) -> None:
        self.targets = load_targets()

    def test_all_eight_targets_present_and_wave32(self) -> None:
        expected = {
            "gfx1030", "gfx1031",
            "gfx1100", "gfx1101", "gfx1150", "gfx1151",
            "gfx1200", "gfx1201",
        }
        self.assertEqual(set(self.targets.keys()), expected)
        for name, spec in self.targets.items():
            self.assertEqual(spec.wave_size, 32, name)
            self.assertEqual(spec.simds_per_cu, 2, name)
            self.assertEqual(spec.lds_banks, 32, name)
            self.assertEqual(spec.lds_per_cu_bytes, 65536, name)
            self.assertTrue(spec.has_dot2_f16 and spec.has_dot4_i8, name)

    def test_vgpr_granule_and_occupancy_math(self) -> None:
        self.assertEqual(calc_wave32_occupancy(self.targets["gfx1030"], 65), (80, 12))
        self.assertEqual(calc_wave32_occupancy(self.targets["gfx1030"], 128), (128, 8))
        self.assertEqual(calc_wave32_occupancy(self.targets["gfx1100"], 190), (192, 8))
        self.assertEqual(calc_wave32_occupancy(self.targets["gfx1100"], 216), (216, 7))
        self.assertEqual(calc_wave32_occupancy(self.targets["gfx1150"], 65), (80, 12))
        self.assertEqual(calc_wave32_occupancy(self.targets["gfx1151"], 190), (192, 8))

    def test_mma_selection_rdna2_vs_rdna3_rdna4(self) -> None:
        prob = TileProblem("g64x64", 64, 64, 64, 8, 4)
        self.assertEqual(solve_schedule(prob, self.targets["gfx1030"]).mma_op, "dot2_f16")
        self.assertEqual(solve_schedule(prob, self.targets["gfx1031"]).mma_op, "dot2_f16")
        self.assertEqual(solve_schedule(prob, self.targets["gfx1100"]).mma_op, "wmma_f16")
        self.assertEqual(solve_schedule(prob, self.targets["gfx1151"]).mma_op, "wmma_f16")
        self.assertEqual(solve_schedule(prob, self.targets["gfx1201"]).mma_op, "wmma_f16")

        i8_prob = TileProblem("q8_64x64", 64, 64, 64, 8, 4, dtype_a="i8", dtype_b="i8")
        self.assertEqual(solve_schedule(i8_prob, self.targets["gfx1030"]).mma_op, "dot4_i8")
        self.assertEqual(solve_schedule(i8_prob, self.targets["gfx1100"]).mma_op, "wmma_i8")

    def test_bank_conflict_free_swizzle_and_double_buffer_limits(self) -> None:
        for prob in DENSE_GEMM_PROBLEMS:
            for arch in ("gfx1030", "gfx1100"):
                sc = solve_schedule(prob, self.targets[arch])
                self.assertTrue(sc.bank_conflict_free, f"{prob.name} on {arch}")
                self.assertLessEqual(
                    2 * sc.stage_bytes,
                    self.targets[arch].lds_per_cu_bytes // sc.min_blocks_per_cu,
                )

        # Simulate 32-bank 16B store mapping across 8 consecutive rows for BK=64 (CPR=8, SRP=1):
        # Every 2 rows (128B = 32 banks) hit disjoint 4-bank groups per chunk.
        cpr, srp, ld = 8, 1, 64
        for row_pair in range(0, 8, 2):
            banks = set()
            for r in (row_pair, row_pair + 1):
                sw = (r // srp) & (cpr - 1)
                byte_off = r * ld * 2 + ((0 ^ sw) << 4)
                b0 = (byte_off // 4) % 32
                for k in range(4):
                    banks.add((b0 + k) % 32)
            self.assertEqual(len(banks), 8)

        # Reject unswizzled power-of-2 stride without padding.
        bad = TileProblem("bad_lds", 64, 64, 64, 8, 4, pad=0, swizzle=False)
        with self.assertRaises(ValueError):
            solve_schedule(bad, self.targets["gfx1030"])

        # Reject LDS overflow on double-buffered oversized tile.
        huge = TileProblem("huge_lds", 128, 128, 128, 8, 16, nbuf=2)
        with self.assertRaises(ValueError):
            solve_schedule(huge, self.targets["gfx1030"])

    def test_l2_l3_cache_policy_and_cu_split_k_scaling(self) -> None:
        prob_sk = TileProblem("sk", 64, 64, 64, 8, 4, split_k=True)
        c36 = plan_cache_policy(self.targets["gfx1030"], prob_sk, m=256, n=256, k=8192, num_cus=36)
        c72 = plan_cache_policy(self.targets["gfx1030"], prob_sk, m=256, n=256, k=8192, num_cus=72)
        c96 = plan_cache_policy(self.targets["gfx1100"], prob_sk, m=256, n=256, k=8192, num_cus=96)
        self.assertLess(c36.recommended_split_k, c72.recommended_split_k)
        self.assertLess(c72.recommended_split_k, c96.recommended_split_k)
        self.assertEqual(c72.rast_m, 8)

        # Decode-like huge cold weights exceeding L3 enable SLC streaming.
        prob_dec = TileProblem("dec", 32, 64, 64, 4, 4)
        cold = plan_cache_policy(self.targets["gfx1030"], prob_dec, m=16, n=16384, k=8192, num_cus=72)
        self.assertTrue(cold.use_slc)

        # Zero-L3 APU (gfx1150) detects large working set exceeding L2/L3 and shrinks rast_m.
        apu_big = plan_cache_policy(self.targets["gfx1150"], prob_sk, m=1024, n=4096, k=8192, num_cus=16)
        self.assertLessEqual(apu_big.rast_m, 4)
        self.assertFalse(apu_big.fits_l3)

    def test_epilogue_and_quant_vgpr_accounting(self) -> None:
        base = TileProblem("qbase", 64, 64, 64, 8, 4)
        sc0 = solve_schedule(base, self.targets["gfx1030"])
        ep = EpilogueDAG((EpilogueOp("bias"), EpilogueOp("gelu_erf"), EpilogueOp("store_f16")))
        qd = QuantDecoderSpec(scheme="hi2_v6", bits=4, group_size=64, hadamard_len=128, use_sdot4=True)
        sc1 = solve_schedule(base, self.targets["gfx1030"], epilogue=ep, quant=qd)
        self.assertGreater(sc1.vgpr_estimate, sc0.vgpr_estimate)

    def test_check_isa_manifest_and_emitter_determinism(self) -> None:
        m2 = emit_check_isa_manifest("gfx1030")
        m3 = emit_check_isa_manifest("gfx1100")
        self.assertEqual(len(m2), 7)
        self.assertEqual(len(m3), 7)
        self.assertIn("v_dot2", m2[0]["require_insns"][0])
        self.assertIn("v_wmma", m3[0]["require_insns"][0])

        self.assertEqual(emit_arch_spec_h(self.targets), emit_arch_spec_h(self.targets))
        self.assertEqual(emit_arch_spec_zig(self.targets), emit_arch_spec_zig(self.targets))
        self.assertEqual(emit_dense_gemm_hip(self.targets), emit_dense_gemm_hip(self.targets))

        # Generated files on disk match emitter output byte-for-byte.
        drifts = write_or_check(REPO_ROOT, check_only=True)
        self.assertEqual(drifts, [], f"Generated files drifted: {drifts}")


class TestCheckIsaOccupancyAndAutotune(unittest.TestCase):
    def setUp(self) -> None:
        self.targets = load_targets()

    def test_check_isa_lds_occupancy_and_cliff_headroom(self) -> None:
        self.assertEqual(check_isa.calc_lds_occupancy("gfx1030", 0, 256), 16)
        self.assertEqual(check_isa.calc_lds_occupancy("gfx1030", 24576, 128), 4)
        self.assertEqual(check_isa.calc_lds_occupancy("gfx1030", 32768, 256), 8)
        self.assertEqual(check_isa.calc_lds_occupancy("gfx1030", 49152, 256), 4)
        self.assertEqual(check_isa.calc_lds_occupancy("gfx1100", 65537, 256), 0)

        self.assertEqual(check_isa.calc_vgpr_headroom_to_cliff("gfx1030", 64), 0)
        self.assertEqual(check_isa.calc_vgpr_headroom_to_cliff("gfx1030", 60), 4)
        self.assertEqual(check_isa.calc_vgpr_headroom_to_cliff("gfx1030", 168), 24)
        self.assertEqual(check_isa.calc_vgpr_headroom_to_cliff("gfx1030", 192), 0)
        self.assertEqual(check_isa.calc_vgpr_headroom_to_cliff("gfx1030", 240), 16)

        self.assertEqual(check_isa.calc_vgpr_headroom_to_cliff("gfx1100", 96), 0)
        self.assertEqual(check_isa.calc_vgpr_headroom_to_cliff("gfx1100", 215), 1)
        self.assertEqual(check_isa.calc_vgpr_headroom_to_cliff("gfx1100", 240), 0)
        self.assertEqual(check_isa.calc_vgpr_headroom_to_cliff("gfx1100", 248), 8)

    def test_check_isa_occupancy_delta_and_json_report(self) -> None:
        meta = {
            "private_segment_fixed_size": 0,
            "vgpr_count": 78,
            "sgpr_count": 40,
            "vgpr_spill_count": 0,
            "sgpr_spill_count": 0,
            "wavefront_size": 32,
            "group_segment_fixed_size": 24576,
        }
        disasm = "0000 <k_test>:\n    v_dot2_f32_f16 v0, v1, v2, v0\n    s_endpgm\n"

        # 78 VGPR -> 80 alloc -> 12w/simd by VGPR, but 24 KiB LDS @ 128 threads -> 4w/simd effective.
        report, errors = check_isa.build_audit_report(
            kernel_name="k_test",
            mcpu="gfx1030",
            meta=meta,
            kd_vgprs=80,
            max_vgprs=128,
            k_dis=disasm,
            require_insns=(r"v_dot2_f32_f16",),
            threads_per_wg=128,
            expected_waves_per_simd=4,
            max_occupancy_delta=0,
        )
        self.assertEqual(errors, [])
        self.assertTrue(report["passed"])
        self.assertEqual(report["vgpr_waves_per_simd"], 12)
        self.assertEqual(report["lds_waves_per_simd"], 4)
        self.assertEqual(report["effective_waves_per_simd"], 4)
        self.assertEqual(report["vgpr_headroom_to_cliff"], 0)
        self.assertEqual(report["occupancy_delta"], 0)

        expected_keys = {
            "kernel", "mcpu", "vgpr", "kd_vgpr", "sgpr", "lds_bytes", "scratch_bytes",
            "vgpr_spill", "sgpr_spill", "vgpr_waves_per_simd", "lds_waves_per_simd",
            "effective_waves_per_simd", "vgpr_headroom_to_cliff",
            "expected_waves_per_simd", "occupancy_delta", "passed",
        }
        self.assertTrue(expected_keys.issubset(report.keys()))

        # Planner expected 8w/simd but LLVM spilled/allocated VGPRs dropping effective to 4w/simd.
        reg_report, reg_errors = check_isa.build_audit_report(
            kernel_name="k_test",
            mcpu="gfx1030",
            meta={**meta, "vgpr_count": 196, "group_segment_fixed_size": 16384},
            kd_vgprs=200,
            max_vgprs=256,
            k_dis=disasm,
            threads_per_wg=128,
            expected_waves_per_simd=8,
            max_occupancy_delta=0,
        )
        self.assertFalse(reg_report["passed"])
        self.assertEqual(reg_report["occupancy_delta"], 4)
        self.assertTrue(any("occupancy regression" in e for e in reg_errors))

        # Exceeding --expected-waves-per-simd (better than expected) must pass.
        gain_report, gain_errors = check_isa.build_audit_report(
            kernel_name="k_test",
            mcpu="gfx1030",
            meta={**meta, "group_segment_fixed_size": 16384},
            kd_vgprs=80,
            max_vgprs=256,
            k_dis=disasm,
            threads_per_wg=128,
            expected_waves_per_simd=6,
            max_occupancy_delta=0,
        )
        self.assertEqual(gain_errors, [])
        self.assertTrue(gain_report["passed"])
        self.assertEqual(gain_report["occupancy_delta"], -2)

        # --min-waves-per-simd enforcement.
        min_report, min_errors = check_isa.build_audit_report(
            kernel_name="k_test",
            mcpu="gfx1030",
            meta=meta,
            kd_vgprs=80,
            max_vgprs=128,
            k_dis=disasm,
            threads_per_wg=128,
            min_waves_per_simd=6,
        )
        self.assertFalse(min_report["passed"])
        self.assertTrue(any("below min 6" in e for e in min_errors))

    def test_autotune_pareto_pruning_and_ranking(self) -> None:
        target = self.targets["gfx1030"]
        p_fast = TileProblem("fast", 64, 64, 64, 8, 4, nbuf=2, srp_override=1)
        p_slow_nb1 = TileProblem("slow_nb1", 64, 64, 64, 8, 4, nbuf=1, srp_override=1)
        p_small = TileProblem("small", 32, 64, 64, 4, 4, nbuf=2, srp_override=1)

        c_fast = autotune.AutotuneCandidate(
            schedule=solve_schedule(p_fast, target, m=64, n=4096, k=4096),
            metrics=autotune.compute_analytical_metrics(
                solve_schedule(p_fast, target, m=64, n=4096, k=4096), 64, 4096, 4096
            ),
        )
        # Artificially degrade LDS/score of dominated variant vs c_fast (or compare nb2 vs nb1 at higher/equal LDS).
        sc_nb1 = solve_schedule(p_slow_nb1, target, m=64, n=4096, k=4096)
        # Construct synthetic strictly dominated candidate (worse nbuf, larger LDS, lower occupancy).
        m_dom = autotune.AnalyticalMetrics(
            **{
                **c_fast.metrics.__dict__,
                "effective_waves_per_simd": c_fast.metrics.effective_waves_per_simd - 1,
                "lds_bytes": c_fast.metrics.lds_bytes + 4096,
                "est_score": c_fast.metrics.est_score - 1.0,
            }
        )
        c_dom = autotune.AutotuneCandidate(schedule=sc_nb1, metrics=m_dom)
        sc_small = solve_schedule(p_small, target, m=64, n=4096, k=4096)
        c_small = autotune.AutotuneCandidate(
            schedule=sc_small,
            metrics=autotune.compute_analytical_metrics(sc_small, 64, 4096, 4096),
        )

        self.assertTrue(autotune.dominates(c_fast, c_dom))
        frontier = autotune.pareto_prune([c_dom, c_small, c_fast])
        names = [c.schedule.problem.name for c in frontier]
        self.assertNotIn("slow_nb1", names)
        self.assertIn("fast", names)
        self.assertIn("small", names)
        self.assertEqual([c.rank for c in frontier], list(range(1, len(frontier) + 1)))
        scores = [c.metrics.est_score for c in frontier]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_autotune_dry_run_cli_and_receipt_schema(self) -> None:
        self.assertIn("dense_gemm", autotune.OP_REGISTRY)
        with tempfile.TemporaryDirectory() as td:
            for arch in ("gfx1030", "gfx1100"):
                out_path = Path(td) / f"receipt_{arch}.json"
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(IR_DIR / "autotune.py"),
                        "--arch",
                        arch,
                        "--op",
                        "dense_gemm",
                        "--m",
                        "64",
                        "--n",
                        "4096",
                        "--k",
                        "4096",
                        "--mode",
                        "dry-run",
                        "--top-k",
                        "6",
                        "--show-target-patch",
                        "--out",
                        str(out_path),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertIn("[HIX2-KIR AUTOTUNE]", proc.stdout)
                self.assertIn("Suggested Target Patch", proc.stdout)
                self.assertTrue(out_path.is_file())

                receipt = json.loads(out_path.read_text(encoding="utf-8"))
                self.assertEqual(receipt["schema_version"], autotune.SCHEMA_VERSION)
                self.assertEqual(receipt["mode"], "dry-run")
                self.assertEqual(receipt["arch"], arch)
                self.assertEqual(receipt["op"], "dense_gemm")
                self.assertEqual(receipt["problem"]["m"], 64)
                self.assertEqual(receipt["problem"]["n"], 4096)
                self.assertEqual(receipt["problem"]["k"], 4096)
                self.assertGreater(receipt["search_stats"]["enumerated"], receipt["search_stats"]["pareto_survivors"])
                self.assertIsNotNone(receipt["winner"])
                self.assertIsNotNone(receipt["target_patch"])
                self.assertEqual(len(receipt["candidates"]), 6)

                winner = receipt["winner"]
                for key in ("rank", "kernel", "params", "analytical", "isa_audit", "bench"):
                    self.assertIn(key, winner)
                for akey in (
                    "vgpr_estimate", "vgpr_alloc", "lds_bytes",
                    "vgpr_waves_per_simd", "lds_waves_per_simd",
                    "effective_waves_per_simd", "vgpr_headroom_to_cliff",
                    "tile_ai", "cu_efficiency", "fits_l1", "fits_l2", "fits_l3", "est_score",
                ):
                    self.assertIn(akey, winner["analytical"])

            # Verify JSON stdout mode produces valid compact JSON.
            json_proc = subprocess.run(
                [
                    sys.executable,
                    str(IR_DIR / "autotune.py"),
                    "--arch",
                    "gfx1030",
                    "--op",
                    "dense_gemm",
                    "--m",
                    "64",
                    "--n",
                    "4096",
                    "--k",
                    "4096",
                    "--mode",
                    "dry-run",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(json_proc.returncode, 0, json_proc.stderr)
            parsed = json.loads(json_proc.stdout)
            self.assertEqual(parsed["arch"], "gfx1030")


class TestVerifyIsaStaticVerifier(unittest.TestCase):
    def test_valid_double_buffered_gemm_passes(self) -> None:
        asm = """\
        .text
        .globl hix2_dense_gemm_dbuf
        .type hix2_dense_gemm_dbuf,@function
hix2_dense_gemm_dbuf:
        buffer_load_dwordx4 v[4:7], v0, s[0:3], 0 offen
        s_waitcnt vmcnt(0)
        ds_write_b128 v1, v[4:7] offset:0
        s_waitcnt lgkmcnt(0)
        s_barrier
.LBB0_1:
        ds_read_b64 v[8:9], v1 offset:0
        buffer_load_dwordx4 v[4:7], v0, s[0:3], s4 offen
        s_waitcnt vmcnt(0)
        ds_write_b128 v2, v[4:7] offset:8192
        s_waitcnt lgkmcnt(0)
        s_barrier
        ds_read_b64 v[10:11], v2 offset:8192
        ds_write_b128 v1, v[4:7] offset:0
        s_waitcnt lgkmcnt(0)
        s_barrier
        s_add_i32 s5, s5, -1
        s_cmp_gt_i32 s5, 0
        s_cbranch_scc1 .LBB0_1
        s_endpgm
"""
        rep = verify_isa.verify_asm_text(asm, kernel="hix2_dense_gemm_dbuf", mcpu="gfx1030")
        self.assertTrue(rep["passed"], rep["errors"])
        krep = rep["kernels"][0]
        self.assertEqual(krep["stats"]["barriers"], 3)
        self.assertEqual(krep["stats"]["back_edges"], 1)
        self.assertEqual(krep["stats"]["max_exec_depth"], 0)

    def test_divergent_barrier_fails_and_restored_barrier_passes(self) -> None:
        bad_asm = """\
        .globl bad_div_bar
bad_div_bar:
        v_cmp_lt_u32_e32 vcc_lo, v0, 16
        s_and_saveexec_b32 s4, vcc_lo
        s_cbranch_execz .L_skip
        s_barrier
.L_skip:
        s_or_b32 exec_lo, exec_lo, s4
        s_endpgm
"""
        bad_rep = verify_isa.verify_asm_text(bad_asm, kernel="bad_div_bar", mcpu="gfx1030")
        self.assertFalse(bad_rep["passed"])
        diags = bad_rep["kernels"][0]["diagnostics"]
        self.assertEqual(len(diags), 1)
        self.assertEqual(diags[0]["rule"], "divergent_barrier")
        self.assertEqual(diags[0]["line"], 6)
        self.assertIn("depth=1", diags[0]["message"])

        good_asm = """\
        .globl ok_restored_bar
ok_restored_bar:
        v_cmp_lt_u32_e32 vcc_lo, v0, 16
        s_and_saveexec_b32 s4, vcc_lo
        s_cbranch_execz .L_join
        v_add_f32 v1, v1, 1.0
.L_join:
        s_or_b32 exec_lo, exec_lo, s4
        s_barrier
        s_endpgm
"""
        good_rep = verify_isa.verify_asm_text(good_asm, kernel="ok_restored_bar", mcpu="gfx1030")
        self.assertTrue(good_rep["passed"], good_rep["errors"])

    def test_lds_missing_barrier_and_loop_backedge_and_war_overwrite(self) -> None:
        # Missing s_barrier between ds_write and ds_read.
        raw_bad = """\
k_missing_bar:
        ds_write_b128 v0, v[4:7]
        s_waitcnt lgkmcnt(0)
        ds_read_b64 v[8:9], v0
        s_endpgm
"""
        r_raw = verify_isa.verify_asm_text(raw_bad, kernel="k_missing_bar")
        self.assertFalse(r_raw["passed"])
        self.assertEqual(r_raw["kernels"][0]["diagnostics"][0]["rule"], "lds_raw_hazard")

        # Missing s_waitcnt lgkmcnt(0) before s_barrier.
        unwaited_bad = """\
k_unwaited_bar:
        ds_write_b128 v0, v[4:7]
        s_barrier
        ds_read_b64 v[8:9], v0
        s_endpgm
"""
        r_unwait = verify_isa.verify_asm_text(unwaited_bad, kernel="k_unwaited_bar")
        self.assertFalse(r_unwait["passed"])
        rules = {d["rule"] for d in r_unwait["kernels"][0]["diagnostics"]}
        self.assertIn("lds_unwaited_barrier", rules)

        # Loop missing trailing s_barrier across back-edge (ds_read -> back-edge -> ds_write).
        loop_bad = """\
k_loop_race:
.L_loop:
        ds_write_b128 v1, v[4:7]
        s_waitcnt lgkmcnt(0)
        s_barrier
        ds_read_b64 v[8:9], v2
        s_cbranch_scc1 .L_loop
        s_endpgm
"""
        r_loop = verify_isa.verify_asm_text(loop_bad, kernel="k_loop_race")
        self.assertFalse(r_loop["passed"])
        self.assertTrue(
            any(d["rule"] == "lds_war_overwrite" for d in r_loop["kernels"][0]["diagnostics"])
        )

        # Double-buffered overwrite of the same slot before consumer s_barrier.
        war_bad = """\
k_war_same_slot:
        ds_write_b128 v0, v[4:7] offset:0
        s_waitcnt lgkmcnt(0)
        s_barrier
        ds_read_b64 v[8:9], v0 offset:0
        ds_write_b128 v0, v[10:13] offset:0
        s_waitcnt lgkmcnt(0)
        s_barrier
        s_endpgm
"""
        r_war = verify_isa.verify_asm_text(war_bad, kernel="k_war_same_slot")
        self.assertFalse(r_war["passed"])
        self.assertEqual(r_war["kernels"][0]["diagnostics"][0]["rule"], "lds_war_overwrite")

    def test_intra_wave_ds_bpermute_and_swizzle_without_barrier_passes(self) -> None:
        asm = """\
k_wave_shuffle:
        ds_bpermute_b32 v2, v1, v0
        ds_swizzle_b32 v3, v2 offset:0x1f
        s_waitcnt lgkmcnt(0)
        s_endpgm
"""
        rep = verify_isa.verify_asm_text(asm, kernel="k_wave_shuffle")
        self.assertTrue(rep["passed"], rep["errors"])
        st = rep["kernels"][0]["stats"]
        self.assertEqual(st["ds_shuffles"], 2)
        self.assertEqual(st["ds_writes"], 0)
        self.assertEqual(st["ds_reads"], 0)

    def test_p2p_release_acquire_and_spin_sleep_checks(self) -> None:
        good_p2p = """\
k_p2p_ok:
        buffer_store_dwordx4 v[0:3], v4, s[0:3], 0 offen
        s_waitcnt_vscnt null, 0
        global_store_dword v[6:7], v8, off glc
        s_waitcnt_vscnt null, 0
        global_atomic_add v10, v[12:13], v14, off glc
        s_waitcnt vmcnt(0)
.L_spin:
        global_load_dword v15, v[16:17], off glc dlc
        s_waitcnt vmcnt(0)
        s_sleep 1
        s_cmp_lt_u32 s8, 1
        s_cbranch_scc1 .L_spin
        buffer_gl1_inv
        buffer_gl0_inv
        s_waitcnt vmcnt(0)
        global_load_dwordx4 v[20:23], v[18:19], off
        s_waitcnt vmcnt(0)
        s_endpgm
"""
        r_ok = verify_isa.verify_asm_text(good_p2p, kernel="k_p2p_ok", check_p2p=True)
        self.assertTrue(r_ok["passed"], r_ok["errors"])

        # Missing s_waitcnt_vscnt(0), missing s_sleep, and missing glc/inv on spin-wait load.
        bad_p2p = """\
k_p2p_bad:
        buffer_store_dwordx4 v[0:3], v4, s[0:3], 0 offen
        global_atomic_add v10, v[12:13], v14, off glc
.L_spin:
        global_load_dword v15, v[16:17], off
        s_waitcnt vmcnt(0)
        s_cbranch_scc1 .L_spin
        s_endpgm
"""
        # Auto-triggered by global_atomic_add even without explicit check_p2p=True.
        r_bad = verify_isa.verify_asm_text(bad_p2p, kernel="k_p2p_bad", check_p2p=False)
        self.assertFalse(r_bad["passed"])
        self.assertTrue(r_bad["kernels"][0]["p2p_auto_triggered"])
        rules = {d["rule"] for d in r_bad["kernels"][0]["diagnostics"]}
        self.assertIn("p2p_missing_wait_vscnt", rules)
        self.assertIn("p2p_missing_acquire_inv", rules)
        self.assertIn("p2p_spin_missing_sleep", rules)

    def test_verify_isa_cli_and_objdump_parsing(self) -> None:
        objdump_txt = """\
0000000000001000 <k_objdump_ok>:
    s_mov_b32 s4, 0                                  // 000000001000: BE840080
    ds_write_b128 v0, v[4:7]                         // 000000001004: D8D80000
    s_waitcnt lgkmcnt(0)                             // 000000001008: BF8CC07F
    s_barrier                                        // 00000000100C: BF8A0000
    ds_read_b64 v[8:9], v0                           // 000000001010: D8D60000
    s_endpgm                                         // 000000001014: BF810000
"""
        with tempfile.TemporaryDirectory() as td:
            asm_path = Path(td) / "k_objdump_ok.s"
            asm_path.write_text(objdump_txt, encoding="utf-8")
            proc = subprocess.run(
                [
                    sys.executable,
                    str(IR_DIR / "verify_isa.py"),
                    "--asm",
                    str(asm_path),
                    "--kernel",
                    "k_objdump_ok",
                    "--mcpu",
                    "gfx1030",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            payload = json.loads(proc.stdout)
            self.assertTrue(payload["passed"])
            self.assertEqual(payload["kernels"][0]["stats"]["ds_writes"], 1)
            self.assertEqual(payload["kernels"][0]["stats"]["ds_reads"], 1)

            bad_path = Path(td) / "bad.s"
            bad_path.write_text("bad_k:\n  s_and_saveexec_b32 s4, vcc_lo\n  s_barrier\n  s_endpgm\n", encoding="utf-8")
            bad_proc = subprocess.run(
                [sys.executable, str(IR_DIR / "verify_isa.py"), "--asm", str(bad_path), "--json"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(bad_proc.returncode, 0)
            bad_payload = json.loads(bad_proc.stdout)
            self.assertFalse(bad_payload["passed"])


class TestAutotuneLlvmKnobsAndTier1Gate(unittest.TestCase):
    def setUp(self) -> None:
        self.targets = load_targets()

    def test_llvm_knob_config_and_hip_propagation(self) -> None:
        knobs = autotune.LlvmKnobConfig(
            unroll_threshold=450,
            sched_strategy="ilp",
            waves_per_eu=4,
            max_waves=8,
            use_slc=True,
        )
        self.assertEqual(knobs.clang_flags(), ["-mllvm", "-unroll-threshold=450", "-mllvm", "-misched=ilp"])
        prob = TileProblem("hix2_test_knob", 64, 64, 64, 8, 4)
        sc = solve_schedule(prob, self.targets["gfx1030"])
        hip_src = autotune.emit_dense_gemm_candidate_hip(sc, self.targets["gfx1030"], llvm_knobs=knobs)
        self.assertIn("amdgpu_waves_per_eu(4, 8)", hip_src)
        self.assertIn("kir_dense_gemm_run<hix2_test_knob_Sched, true, 0, 2>", hip_src)

    def test_autotune_dry_run_sweep_llvm_knobs_cli(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(IR_DIR / "autotune.py"),
                "--arch",
                "gfx1030",
                "--op",
                "dense_gemm",
                "--m",
                "64",
                "--n",
                "4096",
                "--k",
                "4096",
                "--mode",
                "dry-run",
                "--sweep-llvm-knobs",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        receipt = json.loads(proc.stdout)
        self.assertEqual(receipt["schema_version"], autotune.SCHEMA_VERSION)
        self.assertTrue(receipt["search_stats"]["sweep_llvm_knobs"])
        self.assertGreater(receipt["search_stats"]["llvm_knob_candidates"], 0)
        self.assertIsNotNone(receipt["winner"])
        self.assertIn("llvm_knobs", receipt["winner"])
        self.assertIn("sched_strategy", receipt["winner"]["llvm_knobs"])
        self.assertIn("unroll_threshold", receipt["winner"]["llvm_knobs"])
        self.assertIn("waves_per_eu", receipt["winner"]["llvm_knobs"])
        self.assertIn("use_slc", receipt["winner"]["llvm_knobs"])

    def test_tier1_verify_isa_gate_rejects_bad_candidate_before_bench(self) -> None:
        # Simulate compile_and_audit_candidate returning check_isa PASS on first candidate
        # but Tier 1 verify_isa FAIL, and PASS+PASS on second candidate.
        call_idx = {"n": 0}
        bench_calls: list[str] = []

        def fake_compile(cand, **_kwargs):
            idx = call_idx["n"]
            call_idx["n"] += 1
            kname = cand.schedule.problem.name
            audit_ok = {"kernel": kname, "mcpu": "gfx1030", "passed": True, "kd_vgpr": 80, "occupancy_delta": 0}
            if idx == 0:
                v_fail = {"kernel": kname, "passed": False, "errors": ["divergent_barrier"]}
                return None, audit_ok, v_fail
            v_ok = {"kernel": kname, "passed": True, "errors": []}
            return Path(f"/tmp/{kname}.hsaco"), audit_ok, v_ok

        def fake_bench(_exe, _hsaco, cand, **_kwargs):
            bench_calls.append(cand.schedule.problem.name)
            return {
                "latency_us": 12.5,
                "min_us": 12.0,
                "p95_us": 13.0,
                "achieved_bw_gbs": 300.0,
                "pct_peak_bw": 58.6,
                "bw_domain": "HBM",
                "achieved_tflops": 10.0,
                "pct_peak_tflops": 50.0,
                "power_watts": None,
                "max_abs_err": 0.001,
                "rel_l2_err": 0.0005,
                "parity_ok": True,
            }

        with (
            mock.patch.object(autotune, "resolve_rocm_path", return_value=(Path("/bin"), Path("/opt/rocm"))),
            mock.patch.object(autotune, "compile_and_audit_candidate", side_effect=fake_compile),
            mock.patch.object(autotune, "build_hip_bench_runner", return_value=Path("/bin/true")),
            mock.patch.object(autotune, "bench_candidate", side_effect=fake_bench),
        ):
            receipt = autotune.run_autotune(
                arch="gfx1030",
                op="dense_gemm",
                m=64,
                n=4096,
                k=4096,
                mode="bench",
                top_k=3,
                verify_isa_enabled=True,
            )

        self.assertEqual(receipt["search_stats"]["audit_passed"], 3)
        self.assertEqual(receipt["search_stats"]["verify_passed"], 2)
        self.assertEqual(receipt["search_stats"]["benchmarked"], 2)
        self.assertEqual(len(bench_calls), 2)
        self.assertIsNotNone(receipt["winner"])
        self.assertTrue(receipt["winner"]["isa_verify"]["passed"])




class TestHi4KIR(unittest.TestCase):
    """HI4 v0 (W4A4 g32 E4M3) KIR conformance: capability gating + codec math."""

    @classmethod
    def setUpClass(cls):
        cls.targets = load_targets(IR_DIR / "targets.json")

    def test_dot8_i4_is_rdna2_only(self):
        from ir import QuantDecoderSpec

        self.assertTrue(self.targets["gfx1030"].has_dot8_i4)
        self.assertTrue(self.targets["gfx1031"].has_dot8_i4)
        for arch in ("gfx1100", "gfx1151", "gfx1201"):
            self.assertFalse(self.targets[arch].has_dot8_i4, arch)

        prob = TileProblem(name="hi4", bm=64, bn=64, bk=32, tm=4, tn=4, dtype_a="i4", dtype_b="i4")
        qd = QuantDecoderSpec(
            scheme="hi4", bits=4, group_size=32, hadamard_len=128, use_dot8_i4=True
        )
        self.assertEqual(solve_schedule(prob, self.targets["gfx1030"], quant=qd).mma_op, "dot8_i4")
        # RDNA3/4 have no v_dot8_i32_i4; the planner routes int4 to WMMA there.
        # HI4 dispatch itself stays gated on has_dot8_i4 (RDNA2 only).
        self.assertEqual(
            solve_schedule(prob, self.targets["gfx1100"], quant=qd).mma_op, "wmma_i4"
        )

    def test_codec_header_matches_reference(self):
        import shutil

        cc = shutil.which("c++") or shutil.which("clang++")
        if cc is None:
            self.skipTest("no host C++ compiler")
        header_dir = KERNELS_DIR / "hip" / "common"
        prog = r"""
#include <stdio.h>
#include "hix2_hi4_codec.h"
int main() {
    for (int b = 0; b < 128; ++b)
        printf("e %d %.9g\n", b, hix2_kir::hi4_e4m3_to_f32((unsigned char)b));
    unsigned v[4] = {0xFFFFFFFFu, 0x0F0F0F0Fu, 0x12345678u, 0x89ABCDEFu};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            printf("d %d %d %d\n", i, j, hix2_kir::hi4_dot8(v[i], v[j], 0));
    printf("g %.9g\n", hix2_kir::hi4_group_out(1.5f, 2.0f, 0.25f, -2, 32, 8));
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "t.cpp"
            exe = Path(td) / "t"
            src.write_text(prog)
            subprocess.run(
                [cc, "-std=c++14", "-O0", "-I", str(header_dir), str(src), "-o", str(exe)],
                check=True,
                capture_output=True,
            )
            out = subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout

        def ref_e4m3(b):
            s = -1.0 if (b >> 7) & 1 else 1.0
            e = (b >> 3) & 0xF
            m = b & 7
            if e == 0xF and m == 7:
                return 0.0
            if e == 0:
                return s * (m / 8.0) * 2.0 ** -6
            return s * (1.0 + m / 8.0) * 2.0 ** (e - 7)

        def nib(w, j):
            q = (w >> (4 * j)) & 0xF
            return q - 16 if q >= 8 else q

        def ref_dot(a, b):
            return sum(nib(a, j) * nib(b, j) for j in range(8))

        vals = [0xFFFFFFFF, 0x0F0F0F0F, 0x12345678, 0x89ABCDEF]
        e_seen = d_seen = 0
        for line in out.splitlines():
            p = line.split()
            if not p:
                continue
            if p[0] == "e":
                b = int(p[1])
                self.assertAlmostEqual(float(p[2]), ref_e4m3(b), places=5)
                e_seen += 1
            elif p[0] == "d":
                i, j, got = int(p[1]), int(p[2]), int(p[3])
                self.assertEqual(got, ref_dot(vals[i], vals[j]))
                d_seen += 1
            elif p[0] == "g":
                self.assertAlmostEqual(float(p[1]), 1.5 * 2.0 * (0.25 * 8 - 2 * 32), places=4)
        self.assertEqual(e_seen, 128)
        self.assertEqual(d_seen, 16)

if __name__ == "__main__":
    unittest.main(verbosity=2)
