## Summary

<!-- 2-3 sentences: what changed and why. No hype, no filler, no prose walls. -->

## Schematic (optional)

<!-- Compact <= 78-col Unicode/ASCII box-drawing diagram in a ```text block for
     architecture, pipeline, memory-layout, or kernel-tiling changes. -->

```text
```

## Changes

- `path/to/file`: short factual summary of change

## Verification

<!-- Facts only — never invent numbers. Mark skipped/unrun checks explicitly. -->

- [ ] Reuses shared primitives / deduplicated (no copy-paste across models, arches, or hix2↔hi2)
- [ ] Same-PR doc/ABI sync done (CLI/env -> `docs/MANUAL.md` + `docs/ENV_VARS.md` + `--help`; ABI/KIR -> `kir emit --check` + `kir verify-graph`; docs cross-linked instead of duplicated)
- [ ] Host unit tests + tool sanity check passed (`zig build test -Dbuild-hip=false -Dbuild-ebpf=false -Dbuild-metal=false` + `python3 tools/pr_receipt.py --help`; required for docs-only PRs too — mark explicitly as skipped if unrun)
- [ ] 3-arch ISA audit (`gfx1011`, `gfx1030`, `gfx1100`: `wave=32`, `0v/0s` spills, `0B` scratch, `flat_*=0`, `0` `.rela.dyn`) — if `.hip`/`.s` touched
- [ ] `<10s` microbench + oracle gate — if kernel/math touched
- [ ] Serving evals use `--no-expert-profile-save` + disjoint calibration (`5GRAM_OVERLAP == 0`), `kfd_evicted_ms_delta == 0`, `zero_rocm_maps == true`
- [ ] Preserves `Author:` / `Co-authored-by:` trailers and links/closes issue

<details>
<summary>Raw logs / receipts</summary>

```text
```

</details>
