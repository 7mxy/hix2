#!/usr/bin/env python3
"""Unit and optional LLVM hardware-probe tests for RDNA 2 / RDNA 3 VGPR & occupancy checks."""

from __future__ import annotations

import argparse
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_isa


ALL_RDNA_TARGETS = (
    "gfx1010",
    "gfx1011",
    "gfx1012",
    "gfx1030",
    "gfx1031",
    "gfx1032",
    "gfx1033",
    "gfx1034",
    "gfx1035",
    "gfx1036",
    "gfx1100",
    "gfx1101",
    "gfx1102",
    "gfx1103",
)


def test_occupancy_tables() -> None:
    for arch in ("gfx1010", "gfx1011", "gfx1012"):
        assert check_isa.vgpr_file_spec(arch) == (1024, 16), arch
        assert check_isa.lds_cu_spec(arch) == (65536, 2, 20, 512), arch
        assert check_isa.calc_wave32_occupancy(arch, 4) == (16, 20)
        assert check_isa.calc_wave32_occupancy(arch, 48) == (48, 20)
        assert check_isa.calc_wave32_occupancy(arch, 64) == (64, 16)
        assert check_isa.calc_wave32_occupancy(arch, 128) == (128, 8)
        assert check_isa.calc_lds_occupancy(arch, 0, 256) == 20
        assert check_isa.calc_lds_occupancy(arch, 4608, 64) == 14
        assert check_isa.calc_lds_occupancy("gfx1030", 4608, 64) == 12

    for arch in ("gfx1030", "gfx1031", "gfx1032", "gfx1033", "gfx1034", "gfx1035", "gfx1036", "gfx1102", "gfx1103"):
        assert check_isa.vgpr_file_spec(arch) == (1024, 16), arch
        assert check_isa.calc_wave32_occupancy(arch, 4) == (16, 16)
        assert check_isa.calc_wave32_occupancy(arch, 64) == (64, 16)
        assert check_isa.calc_wave32_occupancy(arch, 65) == (80, 12)
        assert check_isa.calc_wave32_occupancy(arch, 112) == (112, 9)
        assert check_isa.calc_wave32_occupancy(arch, 128) == (128, 8)
        assert check_isa.calc_wave32_occupancy(arch, 144) == (144, 7)
        assert check_isa.calc_wave32_occupancy(arch, 160) == (160, 6)
        assert check_isa.calc_wave32_occupancy(arch, 192) == (192, 5)
        assert check_isa.calc_wave32_occupancy(arch, 239) == (240, 4)
        assert check_isa.calc_wave32_occupancy(arch, 256) == (256, 4)

    for arch in ("gfx1100", "gfx1101"):
        assert check_isa.vgpr_file_spec(arch) == (1536, 24), arch
        assert check_isa.calc_wave32_occupancy(arch, 4) == (24, 16)
        assert check_isa.calc_wave32_occupancy(arch, 96) == (96, 16)
        assert check_isa.calc_wave32_occupancy(arch, 97) == (120, 12)
        assert check_isa.calc_wave32_occupancy(arch, 144) == (144, 10)
        assert check_isa.calc_wave32_occupancy(arch, 168) == (168, 9)
        assert check_isa.calc_wave32_occupancy(arch, 191) == (192, 8)
        assert check_isa.calc_wave32_occupancy(arch, 192) == (192, 8)
        assert check_isa.calc_wave32_occupancy(arch, 216) == (216, 7)
        assert check_isa.calc_wave32_occupancy(arch, 240) == (240, 6)
        assert check_isa.calc_wave32_occupancy(arch, 248) == (264, 5)


def test_forbid_and_require_insns() -> None:
    clean_disasm = """
0000000000001000 <my_clean_kernel>:
    global_load_dwordx4 v[0:3], v[4:5], off
    v_dot2_f32_f16 v6, v0, v1, v6
    s_endpgm
0000000000001100 <other_kernel>:
    flat_load_dword v0, v[2:3]
    v_movrels_b32 v0, v1
"""
    sliced = check_isa.extract_kernel_disasm(clean_disasm, "my_clean_kernel")
    assert "flat_load_dword" not in sliced
    check_isa.check_disasm_insns("my_clean_kernel", sliced, require_insns=(r"v_dot2_f32_f16",))

    for bad_label, bad_insn in (
        ("v_movrels", "v_movrels_b32 v0, v1"),
        ("v_movreld", "v_movreld_b32 v0, v1"),
        ("flat_load", "flat_load_dword v0, v[2:3]"),
        ("flat_load_b128", "flat_load_b128 v[0:3], v[4:5]"),
        ("flat_store", "flat_store_dword v[2:3], v0"),
        ("flat_store_b32", "flat_store_b32 v[2:3], v0"),
        ("s_atomic", "s_atomic_add s0, s[2:3], s4"),
        ("buffer_wbinvl1", "buffer_wbinvl1"),
    ):
        dis = f"0000 <k_{bad_label}>:\n    {bad_insn}\n    s_endpgm\n"
        try:
            check_isa.check_disasm_insns(f"k_{bad_label}", dis)
        except AssertionError:
            pass
        else:
            raise AssertionError(f"Expected {bad_insn!r} to be rejected by default forbid checks")

    try:
        check_isa.check_disasm_insns("k_missing_req", sliced, require_insns=(r"v_wmma_f32_16x16x16_f16",))
    except AssertionError:
        pass
    else:
        raise AssertionError("Expected missing required instruction to raise AssertionError")


def compile_probe(llvm_bin: Path, rocm_path: Path, arch: str, waves: int, tmpdir: Path, tag: str) -> tuple[Path, int]:
    hip = tmpdir / f"{tag}.hip"
    asm = tmpdir / f"{tag}.s"
    obj = tmpdir / f"{tag}.o"
    hsaco = tmpdir / f"{tag}.hsaco"
    hip.write_text(
        f"""#include <hip/hip_runtime.h>
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(32, 32), amdgpu_waves_per_eu({waves}, {waves})))
void probe_k(float* p) {{
    p[threadIdx.x] = 1.0f;
}}
""",
        encoding="utf-8",
    )
    subprocess.run(
        [
            str(llvm_bin / "clang"),
            "-x",
            "hip",
            "--cuda-device-only",
            f"--rocm-path={rocm_path}",
            "-O3",
            f"--offload-arch={arch}",
            "-S",
            str(hip),
            "-o",
            str(asm),
        ],
        check=True,
    )
    subprocess.run(
        [str(llvm_bin / "llvm-mc"), "-triple", "amdgcn-amd-amdhsa", f"-mcpu={arch}", "-filetype=obj", str(asm), "-o", str(obj)],
        check=True,
    )
    subprocess.run([str(llvm_bin / "ld.lld"), "-shared", str(obj), "-o", str(hsaco)], check=True)
    m = re.search(r"\.amdhsa_next_free_vgpr\s+(\d+)", asm.read_text(encoding="utf-8"))
    assert m, f"Missing .amdhsa_next_free_vgpr in {asm}"
    return hsaco, int(m.group(1))


def test_llvm_probes(llvm_bin: Path, rocm_path: Path) -> None:
    with tempfile.TemporaryDirectory() as td:
        tmpdir = Path(td)
        for arch in ALL_RDNA_TARGETS:
            for req_waves in (4, 6, 8, 10, 12, 16):
                hsaco, next_free = compile_probe(llvm_bin, rocm_path, arch, req_waves, tmpdir, f"{arch}_w{req_waves}")
                kd_vgprs = check_isa.read_kd_allocated_vgprs(hsaco, "probe_k", 32)
                expected_kd = max(8, ((next_free + 7) // 8) * 8)
                assert kd_vgprs == expected_kd, f"{arch} w={req_waves}: kd={kd_vgprs} != expected {expected_kd}"
                _, got_waves = check_isa.calc_wave32_occupancy(arch, kd_vgprs)
                _, min_waves_hw_cap = check_isa.calc_wave32_occupancy(arch, 256)
                expected_min_waves = min(check_isa.lds_cu_spec(arch)[2], max(req_waves, min_waves_hw_cap))
                assert got_waves >= expected_min_waves, (
                    f"{arch} w={req_waves}: next_free={next_free} kd={kd_vgprs} -> {got_waves}w/simd != {expected_min_waves}"
                )

        # Verify .kd hardware occupancy is reported accurately even when body uses only 2 VGPRs.
        bad_hsaco, next_free = compile_probe(llvm_bin, rocm_path, "gfx1100", 2, tmpdir, "gfx1100_w2_bad")
        assert next_free > 192, f"Expected inflated next_free_vgpr > 192, got {next_free}"
        ok_proc = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve().parent / "check_isa.py"),
                "--llvm-bin",
                str(llvm_bin),
                "--mcpu",
                "gfx1100",
                "--hsaco",
                str(bad_hsaco),
                "--kernel",
                "probe_k",
                "--max-vgprs",
                "192",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert ok_proc.returncode == 0, f"Unexpected check_isa.py failure: {ok_proc.stderr}"
        assert "kd=248, 5w/simd" in ok_proc.stdout, f"Missing .kd occupancy in stdout: {ok_proc.stdout}"
        fail_proc = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve().parent / "check_isa.py"),
                "--llvm-bin",
                str(llvm_bin),
                "--mcpu",
                "gfx1100",
                "--hsaco",
                str(bad_hsaco),
                "--kernel",
                "probe_k",
                "--max-vgprs",
                "1",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert fail_proc.returncode != 0, "check_isa.py must fail when .vgpr_count exceeds --max-vgprs"
        print(f"[TEST-CHECK-ISA PASS] Verified all {len(ALL_RDNA_TARGETS)} RDNA targets against {llvm_bin}")


def make_notes(
    kernel: str = "test_k",
    scratch: int = 0,
    vgpr: int = 64,
    sgpr: int = 107,
    vgpr_spill: int = 0,
    sgpr_spill: int = 0,
    wave: int = 32,
    lds: int = 1024,
) -> str:
    return f"""---
amdhsa.kernels:
  - .agpr_count:     0
    .group_segment_fixed_size: {lds}
    .kernarg_segment_align: 8
    .kernarg_segment_size: 256
    .max_flat_workgroup_size: 256
    .name:           other_clean_kernel
    .private_segment_fixed_size: 0
    .sgpr_count:     32
    .sgpr_spill_count: 0
    .symbol:         other_clean_kernel.kd
    .vgpr_count:     24
    .vgpr_spill_count: 0
    .wavefront_size: 32
  - .agpr_count:     0
    .group_segment_fixed_size: {lds}
    .kernarg_segment_align: 8
    .kernarg_segment_size: 264
    .max_flat_workgroup_size: 256
    .name:           {kernel}
    .private_segment_fixed_size: {scratch}
    .sgpr_count:     {sgpr}
    .sgpr_spill_count: {sgpr_spill}
    .symbol:         {kernel}.kd
    .vgpr_count:     {vgpr}
    .vgpr_spill_count: {vgpr_spill}
    .wavefront_size: {wave}
amdhsa.target:   amdgcn-amd-amdhsa--gfx1030
...
"""


def test_spill_gates() -> None:
    # 0-spill kernel must pass even at SGPR=107 (and other kernel in same notes must not interfere)
    clean_meta = check_isa.parse_kernel_metadata(
        make_notes(kernel="hix2_decode_megakernel", vgpr=96, sgpr=107, vgpr_spill=0, sgpr_spill=0),
        "hix2_decode_megakernel",
    )
    check_isa.validate_kernel_metadata("hix2_decode_megakernel", clean_meta, max_vgprs=128)

    # Non-zero vgpr_spill_count must fail even when scratch == 0
    vgpr_spill_meta = check_isa.parse_kernel_metadata(
        make_notes(kernel="k_vgpr_spill", scratch=0, vgpr_spill=3, sgpr_spill=0),
        "k_vgpr_spill",
    )
    try:
        check_isa.validate_kernel_metadata("k_vgpr_spill", vgpr_spill_meta, max_vgprs=128)
    except AssertionError as exc:
        assert "vgpr_spill_count=3" in str(exc), str(exc)
    else:
        raise AssertionError("Expected non-zero vgpr_spill_count to fail validation")

    # Non-zero sgpr_spill_count (silent SGPR->VGPR spill with scratch=0B) must fail
    sgpr_spill_meta = check_isa.parse_kernel_metadata(
        make_notes(kernel="k_sgpr_spill", scratch=0, sgpr=107, vgpr_spill=0, sgpr_spill=2),
        "k_sgpr_spill",
    )
    try:
        check_isa.validate_kernel_metadata("k_sgpr_spill", sgpr_spill_meta, max_vgprs=128)
    except AssertionError as exc:
        assert "sgpr_spill_count=2" in str(exc), str(exc)
    else:
        raise AssertionError("Expected non-zero sgpr_spill_count to fail validation")

    # Scratch spill must still fail
    scratch_meta = check_isa.parse_kernel_metadata(
        make_notes(kernel="k_scratch", scratch=16, vgpr_spill=0, sgpr_spill=0),
        "k_scratch",
    )
    try:
        check_isa.validate_kernel_metadata("k_scratch", scratch_meta, max_vgprs=128)
    except AssertionError as exc:
        assert "private_segment_fixed_size=16" in str(exc), str(exc)
    else:
        raise AssertionError("Expected non-zero private_segment_fixed_size to fail validation")


def _build_synthetic_elf64(extra_sections: list[tuple[str, int, int, int, bytes, int]]) -> bytes:
    """Build a minimal little-endian ELF64 image with `(name, type, flags, info, data, entsize)`."""
    # Section 0: NULL, Section 1: .shstrtab, Sections 2..N: caller-provided.
    names = [b"", b".shstrtab"] + [sec[0].encode("utf-8") for sec in extra_sections]
    shstr = bytearray()
    name_offs: list[int] = []
    for n in names:
        name_offs.append(len(shstr))
        shstr.extend(n + b"\x00")

    payloads: list[bytes] = [b"", bytes(shstr)] + [sec[4] for sec in extra_sections]
    sh_headers: list[tuple[int, ...]] = []
    cur = 64
    sh_offsets: list[int] = []
    for p in payloads:
        sh_offsets.append(cur if p else 0)
        cur += len(p)

    # SHT_NULL
    sh_headers.append((0, 0, 0, 0, 0, 0, 0, 0, 0, 0))
    # SHT_STRTAB (.shstrtab)
    sh_headers.append((name_offs[1], 3, 0, 0, sh_offsets[1], len(payloads[1]), 0, 0, 1, 0))
    for i, (_nm, sh_type, sh_flags, sh_info, data, sh_entsize) in enumerate(extra_sections):
        idx = i + 2
        sh_headers.append((name_offs[idx], sh_type, sh_flags, 0, sh_offsets[idx], len(data), 0, sh_info, 8, sh_entsize))

    e_shoff = cur
    e_shnum = len(sh_headers)
    e_shstrndx = 1
    out = bytearray(64)
    out[0:4] = b"\x7fELF"
    out[4] = 2  # ELFCLASS64
    out[5] = 1  # ELFDATA2LSB
    out[6] = 1  # EV_CURRENT
    struct.pack_into("<HHIQQQIHHHHHH", out, 16, 3, 224, 1, 0, 0, e_shoff, 0, 64, 0, 0, 64, e_shnum, e_shstrndx)
    for p in payloads:
        out.extend(p)
    for sh in sh_headers:
        out.extend(struct.pack("<IIQQQQIIQQ", *sh))
    return bytes(out)


def test_no_runtime_relocs() -> None:
    rela_abs64 = struct.pack("<QQq", 0x100, 1, 0x200)  # R_AMDGPU_ABS64 (type=1)
    with tempfile.TemporaryDirectory() as td:
        tmpdir = Path(td)

        # 1. Empty .rela.dyn -> PASS
        p_empty = tmpdir / "empty_relocs.hsaco"
        p_empty.write_bytes(_build_synthetic_elf64([(".rela.dyn", 4, 2, 0, b"", 24)]))
        assert check_isa.check_elf_no_runtime_relocs(p_empty) == []

        # 2. Non-empty .rela.dyn with R_AMDGPU_ABS64 into SHF_ALLOC .got -> FAIL
        p_bad = tmpdir / "bad_abs64.hsaco"
        p_bad.write_bytes(
            _build_synthetic_elf64(
                [
                    (".got", 1, 2, 0, b"\x00" * 16, 0),
                    (".rela.dyn", 4, 2, 2, rela_abs64, 24),
                ]
            )
        )
        errs = check_isa.check_elf_no_runtime_relocs(p_bad)
        assert len(errs) == 1, errs
        assert ".rela.dyn" in errs[0] and "R_AMDGPU_ABS64=1" in errs[0], errs[0]

        # 3. Non-empty .rela.debug_info targeting non-alloc .debug_info -> PASS
        p_dbg = tmpdir / "debug_relocs.hsaco"
        p_dbg.write_bytes(
            _build_synthetic_elf64(
                [
                    (".debug_info", 1, 0, 0, b"\x00" * 16, 0),
                    (".rela.debug_info", 4, 0, 2, rela_abs64, 24),
                ]
            )
        )
        assert check_isa.check_elf_no_runtime_relocs(p_dbg) == []

        # 4. Non-empty .rela.text targeting SHF_ALLOC .text -> FAIL
        p_txt = tmpdir / "text_relocs.hsaco"
        p_txt.write_bytes(
            _build_synthetic_elf64(
                [
                    (".text", 1, 6, 0, b"\x00" * 16, 0),
                    (".rela.text", 4, 0, 2, rela_abs64, 24),
                ]
            )
        )
        txt_errs = check_isa.check_elf_no_runtime_relocs(p_txt)
        assert len(txt_errs) == 1 and ".rela.text" in txt_errs[0], txt_errs

        # 5. build_audit_report propagates reloc_errors to passed=False and errors list.
        meta = check_isa.parse_kernel_metadata(make_notes(kernel="clean_k", vgpr=32), "clean_k")
        report, rep_errs = check_isa.build_audit_report(
            kernel_name="clean_k",
            mcpu="gfx1030",
            meta=meta,
            kd_vgprs=32,
            max_vgprs=64,
            k_dis="0000 <clean_k>:\n    s_endpgm\n",
            reloc_errors=errs,
        )
        assert report["passed"] is False and len(rep_errs) == 1 and ".rela.dyn" in rep_errs[0]


def test_llvm_version_recording() -> None:
    assert check_isa.parse_llvm_version("LLVM (http://llvm.org/):\n  LLVM version 24.0.0git\n") == "24.0.0git"
    assert check_isa.parse_llvm_version("  LLVM version 23.0.0git\n") == "23.0.0git"
    assert check_isa.parse_llvm_version("AMD clang version 24.0.0git (foo)\n") == "24.0.0git"
    assert check_isa.parse_llvm_version("no version here\n") == "unknown"

    meta = check_isa.parse_kernel_metadata(make_notes(kernel="ver_k", vgpr=32), "ver_k")
    report, errs = check_isa.build_audit_report(
        kernel_name="ver_k",
        mcpu="gfx1030",
        meta=meta,
        kd_vgprs=32,
        max_vgprs=64,
        k_dis="0000 <ver_k>:\n    s_endpgm\n",
        llvm_version="24.0.0git",
    )
    assert errs == [] and report["passed"] is True
    assert report["llvm_version"] == "24.0.0git"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llvm-bin", type=Path, default=None)
    ap.add_argument("--rocm-path", type=Path, default=Path("/opt/rocm"))
    args = ap.parse_args()

    test_occupancy_tables()
    test_forbid_and_require_insns()
    test_spill_gates()
    test_no_runtime_relocs()
    test_llvm_version_recording()
    if args.llvm_bin is not None:
        test_llvm_probes(args.llvm_bin, args.rocm_path)
    else:
        print("[TEST-CHECK-ISA PASS] Pure Python occupancy, spill & ISA rule assertions passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
