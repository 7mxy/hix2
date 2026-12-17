#!/usr/bin/env python3
"""Verify x86_64 CPU SIMD ISA separation for hix2 AVX2 and AVX-512 objects and binaries."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

EXPECTED_KERNELS = (
    "dot_f16_f32",
    "dot_f32_f16",
    "dot_f32_f32",
    "axpy_f32",
    "axpy_f16_to_f32",
    "gemm_f16_row_range",
    "gemm_f32_f16w_row_range",
    "rmsnorm_f16_row",
    "layernorm_f16_row",
    "layernorm_f32_row",
    "swiglu_f16",
    "swiglu_f32",
    "swiglu_softcap_f16",
    "add_f16",
    "fwht128_f32",
    "hi2_v4_gemv_rows",
    "hi2_v5_gemv_i8_rows",
    "hi2_v5_kfirst_gemv_i8_rows",
    "hi2_v5_kfirst_row_gemv_i8_rows",
    "hi2_v6_gemv_i8_rows",
)

FMA_KERNELS = {
    "dot_f16_f32",
    "dot_f32_f16",
    "dot_f32_f32",
    "axpy_f32",
    "axpy_f16_to_f32",
    "gemm_f16_row_range",
    "gemm_f32_f16w_row_range",
    "rmsnorm_f16_row",
    "layernorm_f16_row",
    "layernorm_f32_row",
    "fwht128_f32",
    "hi2_v4_gemv_rows",
    "hi2_v5_gemv_i8_rows",
    "hi2_v5_kfirst_row_gemv_i8_rows",
    "hi2_v6_gemv_i8_rows",
}

RE_YMM = re.compile(r"\bymm\d+\b")
RE_ZMM = re.compile(r"\bzmm\d+\b")
RE_VFMADD = re.compile(r"\bvfmadd\w*\b")
RE_FUNC_HDR = re.compile(r"^([0-9a-fA-F]+)\s+<([^>]+)>:")
RE_SEC_HDR = re.compile(r"^Disassembly of section\s+([^:]+):")
RE_SYM_LINE = re.compile(r"^([0-9a-fA-F]+)\s+\S+.*?\s+(\S+)\s+\S+\s+(\S+)\s*$")


def run_tool(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr}")
    return proc.stdout


def strip_disasm_noise(line: str) -> str:
    # Strip trailing comments (# ...) and call target annotations (<...>)
    line = re.sub(r"#.*", "", line)
    line = re.sub(r"<[^>]+>", "", line)
    return line


def collect_symbol_aliases(llvm_objdump: str, path: Path) -> tuple[dict[tuple[str, int], set[str]], dict[int, set[str]]]:
    sym_out = run_tool([llvm_objdump, "-t", str(path)])
    by_sec_addr: dict[tuple[str, int], set[str]] = defaultdict(set)
    by_addr: dict[int, set[str]] = defaultdict(set)
    for line in sym_out.splitlines():
        m = re.match(r"^([0-9a-fA-F]+)\s+\S+\s+(?:\S+\s+)?(\S+)\s+[0-9a-fA-F]+\s+(.+?)\s*$", line)
        if not m:
            continue
        addr = int(m.group(1), 16)
        sec = m.group(2)
        name = m.group(3).strip()
        if sec.startswith(".") and name:
            by_sec_addr[(sec, addr)].add(name)
        if name:
            by_addr[addr].add(name)
    return by_sec_addr, by_addr


def parse_disassembly(
    llvm_objdump: str,
    path: Path,
) -> list[tuple[str, int, set[str], int, int, int]]:
    """Return list of (primary_label, addr, all_names, ymm_cnt, zmm_cnt, vfmadd_cnt)."""
    by_sec_addr, by_addr = collect_symbol_aliases(llvm_objdump, path)
    disasm = run_tool([llvm_objdump, "-d", str(path)])

    blocks: list[tuple[str, int, set[str], int, int, int]] = []
    cur_sec = ""
    cur_label: str | None = None
    cur_addr: int = 0
    cur_names: set[str] = set()
    ymm_cnt = 0
    zmm_cnt = 0
    vfmadd_cnt = 0

    def flush() -> None:
        if cur_label is not None:
            blocks.append((cur_label, cur_addr, cur_names, ymm_cnt, zmm_cnt, vfmadd_cnt))

    for line in disasm.splitlines():
        msec = RE_SEC_HDR.match(line)
        if msec:
            flush()
            cur_label = None
            cur_sec = msec.group(1).strip()
            continue
        mhdr = RE_FUNC_HDR.match(line)
        if mhdr:
            flush()
            cur_addr = int(mhdr.group(1), 16)
            cur_label = mhdr.group(2)
            cur_names = {cur_label}
            if (cur_sec, cur_addr) in by_sec_addr:
                cur_names |= by_sec_addr[(cur_sec, cur_addr)]
            elif cur_addr in by_addr:
                cur_names |= by_addr[cur_addr]
            ymm_cnt = 0
            zmm_cnt = 0
            vfmadd_cnt = 0
            continue
        if cur_label is not None:
            clean = strip_disasm_noise(line)
            ymm_cnt += len(RE_YMM.findall(clean))
            zmm_cnt += len(RE_ZMM.findall(clean))
            vfmadd_cnt += len(RE_VFMADD.findall(clean))

    flush()
    return blocks


def is_avx2_symbol(name: str) -> str | None:
    m = re.match(r"^_?hix2_cpu_(.+)_avx2$", name)
    return m.group(1) if m else None


def is_avx512_symbol(name: str) -> str | None:
    m = re.match(r"^_?hix2_cpu_(.+)_avx512$", name)
    return m.group(1) if m else None


def verify_avx2_object(llvm_objdump: str, path: Path) -> None:
    blocks = parse_disassembly(llvm_objdump, path)
    found_kernels: dict[str, tuple[int, int, int]] = {}

    for label, _addr, names, ymm, zmm, vfmadd in blocks:
        if zmm > 0:
            raise AssertionError(f"{path}: AVX2 object function {label!r} emitted {zmm} zmm instruction(s)")
        for name in names:
            kname = is_avx2_symbol(name)
            if kname is not None:
                found_kernels[kname] = (ymm, zmm, vfmadd)

    missing = [k for k in EXPECTED_KERNELS if k not in found_kernels]
    if missing:
        raise AssertionError(f"{path}: missing expected hix2_cpu_*_avx2 functions: {missing}")

    total_ymm = 0
    total_vfmadd = 0
    for kname, (ymm, zmm, vfmadd) in found_kernels.items():
        if zmm != 0:
            raise AssertionError(f"{path}: hix2_cpu_{kname}_avx2 contains zmm instructions ({zmm})")
        if ymm == 0:
            raise AssertionError(f"{path}: hix2_cpu_{kname}_avx2 does not use ymm instructions")
        if kname in FMA_KERNELS and vfmadd == 0:
            raise AssertionError(f"{path}: hix2_cpu_{kname}_avx2 does not use vfmadd instructions")
        total_ymm += ymm
        total_vfmadd += vfmadd

    print(f"[CPU-ISA PASS] {path}: {len(found_kernels)} AVX2 kernels verified (ymm={total_ymm}, vfmadd={total_vfmadd}, zmm=0)")


def verify_avx512_object(llvm_objdump: str, path: Path) -> None:
    blocks = parse_disassembly(llvm_objdump, path)
    found_kernels: dict[str, tuple[int, int, int]] = {}

    for _label, _addr, names, ymm, zmm, vfmadd in blocks:
        for name in names:
            kname = is_avx512_symbol(name)
            if kname is not None:
                found_kernels[kname] = (ymm, zmm, vfmadd)

    missing = [k for k in EXPECTED_KERNELS if k not in found_kernels]
    if missing:
        raise AssertionError(f"{path}: missing expected hix2_cpu_*_avx512 functions: {missing}")

    total_zmm = 0
    total_vfmadd = 0
    for kname, (_ymm, zmm, vfmadd) in found_kernels.items():
        if zmm == 0:
            raise AssertionError(f"{path}: hix2_cpu_{kname}_avx512 does not use zmm instructions")
        if kname in FMA_KERNELS and vfmadd == 0:
            raise AssertionError(f"{path}: hix2_cpu_{kname}_avx512 does not use vfmadd instructions")
        total_zmm += zmm
        total_vfmadd += vfmadd

    print(f"[CPU-ISA PASS] {path}: {len(found_kernels)} AVX-512 kernels verified (zmm={total_zmm}, vfmadd={total_vfmadd})")


def verify_binary(llvm_objdump: str, path: Path) -> None:
    blocks = parse_disassembly(llvm_objdump, path)
    avx2_found: dict[str, tuple[int, int, int]] = {}
    avx512_found: dict[str, tuple[int, int, int]] = {}
    non_avx512_zmm: list[tuple[str, int]] = []

    for label, _addr, names, ymm, zmm, vfmadd in blocks:
        is_512_block = any(
            is_avx512_symbol(n) is not None or "Impl(16)" in n or "avx512" in n.lower()
            for n in names
        )
        for name in names:
            k2 = is_avx2_symbol(name)
            if k2 is not None:
                avx2_found[k2] = (ymm, zmm, vfmadd)
            k5 = is_avx512_symbol(name)
            if k5 is not None:
                avx512_found[k5] = (ymm, zmm, vfmadd)
        if not is_512_block and zmm > 0:
            non_avx512_zmm.append((label, zmm))

    if non_avx512_zmm:
        details = ", ".join(f"{lbl}({cnt})" for lbl, cnt in non_avx512_zmm[:10])
        raise AssertionError(f"{path}: zmm instructions found in non-avx512 functions: {details}")

    for kname, (ymm, zmm, vfmadd) in avx2_found.items():
        if zmm != 0:
            raise AssertionError(f"{path}: hix2_cpu_{kname}_avx2 contains zmm ({zmm})")
        if ymm == 0:
            raise AssertionError(f"{path}: hix2_cpu_{kname}_avx2 has no ymm")
        if kname in FMA_KERNELS and vfmadd == 0:
            raise AssertionError(f"{path}: hix2_cpu_{kname}_avx2 has no vfmadd")

    for kname, (_ymm, zmm, vfmadd) in avx512_found.items():
        if zmm == 0:
            raise AssertionError(f"{path}: hix2_cpu_{kname}_avx512 has no zmm")
        if kname in FMA_KERNELS and vfmadd == 0:
            raise AssertionError(f"{path}: hix2_cpu_{kname}_avx512 has no vfmadd")

    print(
        f"[CPU-ISA PASS] {path}: {len(blocks)} functions scanned, "
        f"avx2={len(avx2_found)}, avx512={len(avx512_found)}, non_avx512_zmm=0"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--llvm-objdump", default="llvm-objdump", help="Path to llvm-objdump binary")
    ap.add_argument("--bin", type=Path, default=None, help="Path to linked ELF/Mach-O binary")
    ap.add_argument("--obj-avx2", type=Path, default=None, help="Path to compiled AVX2 object file")
    ap.add_argument("--obj-avx512", type=Path, default=None, help="Path to compiled AVX-512 object file")
    args = ap.parse_args()

    if args.bin is None and args.obj_avx2 is None and args.obj_avx512 is None:
        ap.error("At least one of --bin, --obj-avx2, or --obj-avx512 must be specified")

    if args.obj_avx2 is not None:
        verify_avx2_object(args.llvm_objdump, args.obj_avx2)
    if args.obj_avx512 is not None:
        verify_avx512_object(args.llvm_objdump, args.obj_avx512)
    if args.bin is not None:
        verify_binary(args.llvm_objdump, args.bin)
    return 0


if __name__ == "__main__":
    sys.exit(main())
