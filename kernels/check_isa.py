#!/usr/bin/env python3
"""ISA and metadata audit gate for offline-compiled RDNA 2 / RDNA 3 .hsaco binaries."""

from __future__ import annotations

import argparse
import json
import re
import struct
import subprocess
import sys
from pathlib import Path


_RDNA3_LARGE_VGPR_ARCHES = {"gfx1100", "gfx1101", "gfx1151"}
_SHT_RELA = 4
_SHT_REL = 9
_SHF_ALLOC = 0x2
_SHN_XINDEX = 0xFFFF
_DYNAMIC_RELOC_SECTIONS = {b".rela.dyn", b".rel.dyn", b".rela.plt", b".rel.plt"}
_R_AMDGPU_ABS64 = 1
DEFAULT_FORBID_INSNS = (
    r"\bs_atomic_",
    r"\bbuffer_wbinvl1\b",
    r"\bv_movrel",
    r"flat_load_|flat_store_",
)


def vgpr_file_spec(mcpu: str) -> tuple[int, int]:
    """Return (vgprs_per_simd, wave32_occupancy_granularity) for the target RDNA arch."""
    base = mcpu.split(":", 1)[0].strip().lower()
    if base in _RDNA3_LARGE_VGPR_ARCHES:
        # Phoenix/Navi31/Navi32 big pools: 1536 VGPRs/SIMD, occupancy step 24 in Wave32.
        return 1536, 24
    # RDNA 2 (gfx103x) and Navi33/Phoenix2 (gfx1102/gfx1103): 1024 VGPRs/SIMD, occupancy step 16.
    return 1024, 16


def calc_wave32_occupancy(mcpu: str, vgprs: int) -> tuple[int, int]:
    """Return (granulated_vgprs_for_occupancy, waves_per_simd) for Wave32."""
    pool, gran = vgpr_file_spec(mcpu)
    _, _, max_waves_per_simd, _ = lds_cu_spec(mcpu)
    vgpr_alloc = max(gran, ((max(1, vgprs) + gran - 1) // gran) * gran)
    waves_per_simd = min(max_waves_per_simd, pool // vgpr_alloc)
    return vgpr_alloc, waves_per_simd


def lds_cu_spec(mcpu: str) -> tuple[int, int, int, int]:
    """Return (lds_per_cu_bytes, simds_per_cu, max_waves_per_simd, lds_alloc_granule) for RDNA1/2/3/4."""
    base = mcpu.split(":", 1)[0].strip().lower()
    if base.startswith("gfx101"):
        return 65536, 2, 20, 512
    return 65536, 2, 16, 1024


def calc_lds_occupancy(mcpu: str, lds_bytes: int, threads_per_wg: int) -> int:
    """Return LDS-limited waves/SIMD assuming 64 KiB LDS/CU and 2 SIMDs/CU."""
    if threads_per_wg <= 0:
        raise ValueError(f"threads_per_wg must be positive, got {threads_per_wg}")
    lds_per_cu, simds_per_cu, max_waves_per_simd, lds_granule = lds_cu_spec(mcpu)
    if lds_bytes <= 0:
        return max_waves_per_simd
    alloc_lds = ((lds_bytes + lds_granule - 1) // lds_granule) * lds_granule
    blocks_per_cu = lds_per_cu // alloc_lds
    if blocks_per_cu <= 0:
        return 0
    waves_per_wg = (threads_per_wg + 31) // 32
    waves_per_simd = (blocks_per_cu * waves_per_wg + simds_per_cu - 1) // simds_per_cu
    return min(max_waves_per_simd, waves_per_simd)


def calc_vgpr_headroom_to_cliff(mcpu: str, vgprs: int) -> int:
    """Return VGPRs remaining before crossing into a bucket that drops waves/SIMD."""
    pool, gran = vgpr_file_spec(mcpu)
    _, waves_per_simd = calc_wave32_occupancy(mcpu, vgprs)
    cliff_vgprs = min(256, ((pool // max(1, waves_per_simd)) // gran) * gran)
    return max(0, cliff_vgprs - max(1, vgprs))


def _cstr(table: bytes, off: int) -> bytes:
    if off < 0 or off >= len(table):
        return b""
    end = table.find(b"\x00", off)
    return table[off : end if end >= 0 else len(table)]


def _parse_elf64_sections(hsaco_path: str | Path) -> tuple[bytes, list[tuple[int, ...]], bytes]:
    """Parse section headers and section-header string table from a little-endian ELF64 file."""
    data = Path(hsaco_path).read_bytes()
    if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise AssertionError(f"{hsaco_path}: expected 64-bit little-endian ELF HSACO")
    e_shoff = struct.unpack_from("<Q", data, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 58)
    if e_shoff == 0:
        return data, [], b""
    if e_shentsize < 64 or e_shoff + e_shentsize > len(data):
        raise AssertionError(f"{hsaco_path}: invalid ELF64 section header table")
    sh0 = struct.unpack_from("<IIQQQQIIQQ", data, e_shoff)
    if e_shnum == 0:
        e_shnum = sh0[5]
    if e_shnum == 0:
        return data, [], b""
    if e_shstrndx == _SHN_XINDEX:
        e_shstrndx = sh0[6]
    if e_shoff + e_shnum * e_shentsize > len(data):
        raise AssertionError(f"{hsaco_path}: truncated ELF64 section header table")
    sections = [
        struct.unpack_from("<IIQQQQIIQQ", data, e_shoff + i * e_shentsize)
        for i in range(e_shnum)
    ]
    shstr = b""
    if 0 < e_shstrndx < len(sections):
        sec = sections[e_shstrndx]
        if sec[4] + sec[5] > len(data):
            raise AssertionError(f"{hsaco_path}: truncated ELF64 shstrtab")
        shstr = data[sec[4] : sec[4] + sec[5]]
    return data, sections, shstr


def check_elf_no_runtime_relocs(hsaco_path: str | Path) -> list[str]:
    """Reject non-empty runtime ELF64 relocations (e.g. `.rela.dyn` / `.got` `R_AMDGPU_ABS64`).

    `kfd_aql` maps `PT_LOAD` segments directly without patching dynamic relocations or `.got`
    entries, so runtime relocations leave VA `0x0` at execution time. Non-allocated debug
    relocation sections (`.rela.debug*` / `.rel.debug*`) are ignored.
    """
    data, sections, shstr = _parse_elf64_sections(hsaco_path)
    errors: list[str] = []
    for sh_name_off, sh_type, sh_flags, _sh_addr, sh_off, sh_size, _sh_link, sh_info, _sh_align, sh_entsize in sections:
        if sh_type not in (_SHT_RELA, _SHT_REL) or sh_size == 0:
            continue
        name = _cstr(shstr, sh_name_off)
        target_alloc = False
        if 0 < sh_info < len(sections):
            target_alloc = (sections[sh_info][2] & _SHF_ALLOC) != 0
        is_runtime = (
            (sh_flags & _SHF_ALLOC) != 0
            or name in _DYNAMIC_RELOC_SECTIONS
            or (target_alloc and not name.startswith((b".rela.debug", b".rel.debug")))
        )
        if not is_runtime:
            continue
        sec_label = name.decode("utf-8", "replace") or "<unnamed>"
        default_ent = 24 if sh_type == _SHT_RELA else 16
        ent_sz = sh_entsize if sh_entsize >= default_ent else default_ent
        if sh_off + sh_size > len(data) or sh_size < ent_sz:
            errors.append(
                f"{hsaco_path}: malformed runtime relocation section {sec_label} "
                f"(size={sh_size}, entsize={ent_sz})"
            )
            continue
        n_rel = sh_size // ent_sz
        abs64_cnt = 0
        sample_types: list[int] = []
        for off in range(sh_off, sh_off + n_rel * ent_sz, ent_sz):
            r_info = struct.unpack_from("<Q", data, off + 8)[0]
            r_type = r_info & 0xFFFFFFFF
            if r_type == _R_AMDGPU_ABS64:
                abs64_cnt += 1
            if len(sample_types) < 4 and r_type not in sample_types:
                sample_types.append(r_type)
        errors.append(
            f"{hsaco_path}: forbidden runtime relocation section {sec_label} "
            f"({n_rel} entries, R_AMDGPU_ABS64={abs64_cnt}, types={sample_types}); "
            f"kfd_aql does not patch .got/.rela.dyn at load time"
        )
    return errors


def read_kd_allocated_vgprs(hsaco_path: str | Path, kernel_name: str, wave_sz: int) -> int:
    """Decode hardware COMPUTE_PGM_RSRC1.VGPRS from `<kernel>.kd` in an AMDGPU ELF64 code object."""
    data, sections, _shstr = _parse_elf64_sections(hsaco_path)
    kd_sym = f"{kernel_name}.kd".encode("utf-8")
    for _name, sh_type, _flags, _addr, sh_off, sh_size, sh_link, _info, _align, sh_entsize in sections:
        if sh_type not in (2, 11) or sh_entsize == 0:  # SHT_SYMTAB or SHT_DYNSYM
            continue
        strtab = sections[sh_link]
        strs = data[strtab[4] : strtab[4] + strtab[5]]
        for off in range(sh_off, sh_off + sh_size, sh_entsize):
            st_name, _info_b, _other, st_shndx, st_value, _st_size = struct.unpack_from("<IBBHQQ", data, off)
            end = strs.find(b"\x00", st_name)
            sym_name = strs[st_name : end if end >= 0 else len(strs)]
            if sym_name == kd_sym:
                if st_shndx >= len(sections):
                    raise AssertionError(f"{kernel_name}.kd has invalid section index {st_shndx}")
                sec = sections[st_shndx]
                kd_off = sec[4] + (st_value - sec[3])
                if kd_off + 0x34 > len(data):
                    raise AssertionError(f"{kernel_name}.kd truncated at offset 0x{kd_off:x}")
                rsrc1 = struct.unpack_from("<I", data, kd_off + 0x30)[0]
                gran_vgpr = rsrc1 & 0x3F
                step = 8 if wave_sz == 32 else 4
                return (gran_vgpr + 1) * step
    raise AssertionError(f"Kernel descriptor symbol {kernel_name}.kd not found in {hsaco_path}")


def run_tool(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr}")
    return proc.stdout


def extract_kernel_disasm(disasm: str, kernel_name: str) -> str:
    """Slice disassembly for a specific kernel symbol if present."""
    m_sym = re.search(rf"<{re.escape(kernel_name)}>:", disasm)
    if not m_sym:
        return disasm
    start = m_sym.start()
    m_next = re.search(r"\n[0-9a-f]+\s+<[^>]+>:", disasm[m_sym.end() :])
    end = m_sym.end() + m_next.start() if m_next else len(disasm)
    return disasm[start:end]


def check_disasm_insns(
    kernel_name: str,
    k_dis: str,
    require_insns: list[str] | tuple[str, ...] = (),
    forbid_insns: list[str] | tuple[str, ...] = (),
) -> None:
    """Verify required and forbidden ISA instruction regexes against kernel disassembly."""
    for pat in require_insns:
        if not re.search(pat, k_dis):
            raise AssertionError(f"{kernel_name}: required ISA pattern {pat!r} not found in:\n{k_dis}")
    for pat in (*forbid_insns, *DEFAULT_FORBID_INSNS):
        if re.search(pat, k_dis):
            raise AssertionError(f"{kernel_name}: forbidden ISA pattern {pat!r} found in:\n{k_dis}")


def default_llvm_bin() -> str:
    """Prefer CI-matching ROCm 10.2.x LLVM bin dir, then allowed 7.14.x, then /opt/rocm."""
    for cand in (Path("/opt/rocm/core-10.2/llvm/bin"), Path("/opt/rocm-10.2.0/llvm/bin")):
        if (cand / "clang").is_file():
            return str(cand)
    rocm_ver = Path("/opt/rocm/.info/version")
    ver_text = rocm_ver.read_text(encoding="utf-8", errors="ignore").strip() if rocm_ver.is_file() else ""
    if ver_text.startswith("10.2.") and Path("/opt/rocm/llvm/bin/clang").is_file():
        return "/opt/rocm/llvm/bin"
    for cand in (Path("/opt/rocm/core-7.14/llvm/bin"), Path("/opt/rocm-7.14.0/llvm/bin")):
        if (cand / "clang").is_file():
            return str(cand)
    if ver_text.startswith("7.14.") and Path("/opt/rocm/llvm/bin/clang").is_file():
        return "/opt/rocm/llvm/bin"
    if Path("/opt/rocm/llvm/bin/clang").is_file():
        return "/opt/rocm/llvm/bin"
    return "/opt/rocm/core-10.2/llvm/bin"


def parse_llvm_version(text: str) -> str:
    """Extract LLVM/clang version string from `--version` output, or `'unknown'`."""
    for pat in (r"LLVM version\s+([^\s]+)", r"clang version\s+([^\s]+)"):
        m = re.search(pat, text)
        if m:
            return m.group(1)
    return "unknown"


def detect_llvm_version(llvm_bin: Path) -> str:
    """Probe `llvm-objdump --version` (falling back to `clang --version`)."""
    for tool in ("llvm-objdump", "clang"):
        exe = llvm_bin / tool
        try:
            proc = subprocess.run([str(exe), "--version"], capture_output=True, text=True, check=False)
        except (OSError, subprocess.SubprocessError):
            continue
        if proc.returncode == 0:
            ver = parse_llvm_version(proc.stdout + "\n" + proc.stderr)
            if ver != "unknown":
                return ver
    return "unknown"


def extract_kernel_metadata_block(notes: str, kernel_name: str) -> str:
    """Extract the NT_AMDGPU_METADATA YAML block for `kernel_name`."""
    kpat = re.compile(
        r"-\s+\.agpr_count:.*?(?=\n\s*-\s+\.agpr_count:|\n\s*amdhsa\.target:|\Z)",
        re.S,
    )
    for m in kpat.finditer(notes):
        chunk = m.group(0)
        if (
            f".name:           {kernel_name}" in chunk
            or f".name: {kernel_name}" in chunk
            or re.search(rf"\.name:\s+{re.escape(kernel_name)}\b", chunk)
        ):
            return chunk
    # Fallback if keys are ordered differently
    idx = notes.find(kernel_name)
    if idx < 0:
        raise AssertionError(f"Kernel {kernel_name!r} missing from NT_AMDGPU_METADATA")
    lo = notes.rfind("- .", 0, idx)
    hi = notes.find("\n  - .", idx)
    return notes[lo if lo >= 0 else 0 : hi if hi >= 0 else len(notes)]


def parse_kernel_metadata(notes: str, kernel_name: str) -> dict[str, int]:
    """Parse key AMDHSA metadata integer fields for `kernel_name` from `llvm-readelf --notes`."""
    block = extract_kernel_metadata_block(notes, kernel_name)

    def get_int(key: str) -> int:
        m = re.search(rf"\.{re.escape(key)}:\s+(\d+)", block)
        if not m:
            raise AssertionError(f"Missing .{key} in metadata for {kernel_name}:\n{block}")
        return int(m.group(1))

    return {
        "private_segment_fixed_size": get_int("private_segment_fixed_size"),
        "vgpr_count": get_int("vgpr_count"),
        "sgpr_count": get_int("sgpr_count"),
        "vgpr_spill_count": get_int("vgpr_spill_count"),
        "sgpr_spill_count": get_int("sgpr_spill_count"),
        "wavefront_size": get_int("wavefront_size"),
        "group_segment_fixed_size": get_int("group_segment_fixed_size"),
    }


def validate_kernel_metadata(kernel_name: str, meta: dict[str, int], max_vgprs: int) -> None:
    """Enforce zero scratch, zero VGPR/SGPR spills, Wave32, and VGPR budget."""
    private_sz = meta["private_segment_fixed_size"]
    vgpr_spill = meta["vgpr_spill_count"]
    sgpr_spill = meta["sgpr_spill_count"]
    vgprs = meta["vgpr_count"]
    wave_sz = meta["wavefront_size"]

    assert private_sz == 0, f"{kernel_name}: scratch spill detected (private_segment_fixed_size={private_sz})"
    assert vgpr_spill == 0, f"{kernel_name}: VGPR spill detected (vgpr_spill_count={vgpr_spill})"
    assert sgpr_spill == 0, f"{kernel_name}: SGPR spill detected (sgpr_spill_count={sgpr_spill})"
    assert wave_sz == 32, f"{kernel_name}: expected wave32, got wavefront_size={wave_sz}"
    assert vgprs <= max_vgprs, f"{kernel_name}: vgpr_count={vgprs} exceeds max {max_vgprs}"


def build_audit_report(
    *,
    kernel_name: str,
    mcpu: str,
    meta: dict[str, int],
    kd_vgprs: int,
    max_vgprs: int,
    k_dis: str,
    require_insns: list[str] | tuple[str, ...] = (),
    forbid_insns: list[str] | tuple[str, ...] = (),
    threads_per_wg: int | None = None,
    min_waves_per_simd: int | None = None,
    expected_waves_per_simd: int | None = None,
    max_occupancy_delta: int | None = None,
    reloc_errors: list[str] | tuple[str, ...] = (),
    llvm_version: str | None = None,
) -> tuple[dict[str, object], list[str]]:
    """Run metadata, ISA instruction, relocation, and occupancy-delta checks and return (report, errors)."""
    errors: list[str] = list(reloc_errors)
    for check_fn in (
        lambda: validate_kernel_metadata(kernel_name, meta, max_vgprs),
        lambda: check_disasm_insns(kernel_name, k_dis, require_insns, forbid_insns),
    ):
        try:
            check_fn()
        except AssertionError as exc:
            errors.append(str(exc))

    vgprs = meta["vgpr_count"]
    eff_vgprs = max(vgprs, kd_vgprs)
    _, vgpr_waves_per_simd = calc_wave32_occupancy(mcpu, eff_vgprs)
    lds_sz = meta["group_segment_fixed_size"]
    lds_waves_per_simd = (
        calc_lds_occupancy(mcpu, lds_sz, threads_per_wg)
        if threads_per_wg is not None
        else None
    )
    effective_waves_per_simd = (
        min(vgpr_waves_per_simd, lds_waves_per_simd)
        if lds_waves_per_simd is not None
        else vgpr_waves_per_simd
    )
    vgpr_headroom = calc_vgpr_headroom_to_cliff(mcpu, eff_vgprs)

    if min_waves_per_simd is not None and effective_waves_per_simd < min_waves_per_simd:
        errors.append(
            f"{kernel_name}: effective_waves_per_simd={effective_waves_per_simd} "
            f"below min {min_waves_per_simd} "
            f"(vgpr={vgpr_waves_per_simd}w/simd, lds={lds_waves_per_simd}w/simd)"
        )

    occupancy_delta: int | None = None
    if expected_waves_per_simd is not None:
        occupancy_delta = expected_waves_per_simd - effective_waves_per_simd
        delta_cap = 0 if max_occupancy_delta is None else max_occupancy_delta
        if occupancy_delta > delta_cap:
            errors.append(
                f"{kernel_name}: occupancy regression delta={occupancy_delta} > max {delta_cap} "
                f"(expected={expected_waves_per_simd}w/simd, effective={effective_waves_per_simd}w/simd, "
                f"vgpr={vgpr_waves_per_simd}w/simd, lds={lds_waves_per_simd}w/simd)"
            )

    payload: dict[str, object] = {
        "kernel": kernel_name,
        "mcpu": mcpu,
        "vgpr": vgprs,
        "kd_vgpr": kd_vgprs,
        "sgpr": meta["sgpr_count"],
        "lds_bytes": lds_sz,
        "scratch_bytes": meta["private_segment_fixed_size"],
        "vgpr_spill": meta["vgpr_spill_count"],
        "sgpr_spill": meta["sgpr_spill_count"],
        "vgpr_waves_per_simd": vgpr_waves_per_simd,
        "lds_waves_per_simd": lds_waves_per_simd,
        "effective_waves_per_simd": effective_waves_per_simd,
        "vgpr_headroom_to_cliff": vgpr_headroom,
        "expected_waves_per_simd": expected_waves_per_simd,
        "occupancy_delta": occupancy_delta,
        "passed": len(errors) == 0,
        "errors": errors,
    }
    if llvm_version is not None:
        payload["llvm_version"] = llvm_version
    return payload, errors


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llvm-bin", default=default_llvm_bin())
    ap.add_argument("--mcpu", default="gfx1030")
    ap.add_argument("--hsaco", required=True)
    ap.add_argument("--kernel", required=True)
    ap.add_argument("--max-vgprs", type=int, required=True)
    ap.add_argument("--require-insn", action="append", default=[])
    ap.add_argument("--forbid-insn", action="append", default=[])
    ap.add_argument("--threads-per-wg", type=int, default=None)
    ap.add_argument("--min-waves-per-simd", type=int, default=None)
    ap.add_argument("--expected-waves-per-simd", type=int, default=None)
    ap.add_argument("--max-occupancy-delta", type=int, default=None)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    llvm_bin = Path(args.llvm_bin)
    llvm_ver = detect_llvm_version(llvm_bin)
    notes = run_tool([str(llvm_bin / "llvm-readelf"), "--notes", args.hsaco])
    disasm = run_tool([str(llvm_bin / "llvm-objdump"), f"--mcpu={args.mcpu}", "-d", args.hsaco])

    meta = parse_kernel_metadata(notes, args.kernel)
    wave_sz = meta["wavefront_size"]
    kd_vgprs = read_kd_allocated_vgprs(args.hsaco, args.kernel, wave_sz if wave_sz in (32, 64) else 32)
    reloc_errors = check_elf_no_runtime_relocs(args.hsaco)
    k_dis = extract_kernel_disasm(disasm, args.kernel)

    payload, errors = build_audit_report(
        kernel_name=args.kernel,
        mcpu=args.mcpu,
        meta=meta,
        kd_vgprs=kd_vgprs,
        max_vgprs=args.max_vgprs,
        k_dis=k_dis,
        require_insns=args.require_insn,
        forbid_insns=args.forbid_insn,
        threads_per_wg=args.threads_per_wg,
        min_waves_per_simd=args.min_waves_per_simd,
        expected_waves_per_simd=args.expected_waves_per_simd,
        max_occupancy_delta=args.max_occupancy_delta,
        reloc_errors=reloc_errors,
        llvm_version=llvm_ver,
    )

    if args.json:
        print(json.dumps(payload, separators=(",", ":")))
        return 0 if not errors else 1

    if errors:
        raise AssertionError(errors[0])

    vgprs = meta["vgpr_count"]
    sgprs = meta["sgpr_count"]
    vgpr_spill = meta["vgpr_spill_count"]
    sgpr_spill = meta["sgpr_spill_count"]
    lds_sz = meta["group_segment_fixed_size"]
    private_sz = meta["private_segment_fixed_size"]
    waves_per_simd = payload["effective_waves_per_simd"]
    print(
        f"[ISA-AUDIT PASS] {args.kernel}: wave={wave_sz} vgpr={vgprs}/{args.max_vgprs} "
        f"(kd={kd_vgprs}, {waves_per_simd}w/simd) sgpr={sgprs} "
        f"spill={vgpr_spill}v/{sgpr_spill}s lds={lds_sz}B scratch={private_sz}B "
        f"llvm={llvm_ver}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
