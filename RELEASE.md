# Release Guide (`hix2`)

Rules for cutting, documenting, and editing GitHub releases of `hix2`.

## Pre-Release Gates

Before tagging `vX.Y.Z`:

- `main` CI is green (`0` failing checks) and zero P0 or correctness blockers remain open.
- Runtime invariant holds: `zero_rocm_maps=true` (static `musl` binary links no ROCm libraries).
- Offline `.hsaco` kernels pass 3-arch ISA audits (`gfx1011`, `gfx1030`, `gfx1100`): `wave=32`, `scratch=0B`, `0v/0s` spills, zero runtime relocations.
- Release assets are verified: `SHA256SUMS.txt` matches `hix2-vX.Y.Z-linux-x86_64-rdna.tar.gz`, and the promoted `ghcr.io/blivioniag/hix2:vX.Y.Z` digest matches the qualified `main` build.

## Release Notes Format

Write release notes for humans first — clear, scannable, and free of dense flag or kernel walls:

1. **Plain-English Summary (2–3 sentences):** State what users actually get.
2. **At-a-Glance Highlights Table:** `| Area | What Changed | Measured Impact |`. Always report **both prefill and decode** for performance claims, strictly grounded in merged receipts/PRs (never invent numbers; mark non-bench items clearly as correctness or infrastructure).
3. **Box-Drawing Schematic (when helpful):** One aligned Unicode box-drawing diagram inside a ```` ```text ```` fenced block (`┌─┐ │ └─┘ ──▶ ▼ ◀──▶`, strictly `<= 78` columns, pure single-width box-drawing + ASCII — no emojis or double-width glyphs inside boxes). **Never use ```` ```mermaid ```` in release notes** — GitHub's `/releases` and `/releases/tag/...` pages disable Mermaid rendering and show it as raw syntax-highlighted source code.
4. **Collapsible `<details>` Sections:** Put Docker/tarball Quick Start commands and the full PR list inside `<details>` blocks so boilerplate never buries the highlights.

## Contributors & Attribution (Mandatory)

Every release must credit every human contributor in `## Contributors`:

- Collect unique human authors from `git log <prev_tag>..<tag>` (`Author:` **and** `Co-authored-by:` trailers) cross-referenced with merged PR authors on GitHub.
- Exclude bots (`dependabot`, `github-actions`, `codex`, `coderabbit`, `*[bot]`) and AI assistant co-author trailers.
- Preserve `Co-authored-by:` trailers when squash-merging PRs or porting commits.
- End every release with `**Full Changelog:** https://github.com/BlivionIaG/hix2/compare/<prev_tag>...<tag>`.

## Tag & Asset Hygiene

- **Never rewrite published tags or binary assets.** Edit only release descriptions (`gh release edit --notes-file`).
- **Back up existing release bodies** before bulk edits so changes remain reversible.
- Verify balanced `<details>`/`</details>` tags, balanced code fences, zero ```` ```mermaid ```` blocks, `<= 78`-column aligned box-drawing schematics, and exact asset/compare URLs after publishing.

## Publishing Workflow (`release.yml` → Final Notes)

`.github/workflows/release.yml` (`Publish GitHub Release`, `softprops/action-gh-release@v2` with `generate_release_notes: true`) currently emits a static Docker/tarball boilerplate plus GitHub's generated PR list on `refs/tags/v*` pushes. It does not yet consume or validate a release-specific notes file, so every automated release publish must be followed immediately by:

1. Back up the auto-generated release body: `gh release view vX.Y.Z --json body -q .body > backup-vX.Y.Z.md`.
2. Fill out the template below using the real `git log` / merged PRs / receipts and paste the generated PR list inside `<details><summary>Included PRs (N)</summary>…</details>`.
3. Publish the final human-readable notes without touching tags or assets: `gh release edit vX.Y.Z --notes-file notes-vX.Y.Z.md`.

*(Automating `release.yml` to consume and validate a prepared notes file before publishing is left as a separate CI follow-up so this guide stays docs-only.)*

## Template (`v0.6.9+`)

````markdown
## hix2 vX.Y.Z — RDNA1/RDNA2/RDNA3 (`gfx1011` / `gfx1030` / `gfx1100`) Bare-Metal KFD/AQL Engine & Apple Silicon Metal 4

<2–3 sentence plain-English summary of what users actually get.>

### At-a-Glance Highlights

| Area | What Changed | Measured Impact |
| --- | --- | --- |
| <Area> (`#NNN`) | <Plain-English change> | **Prefill:** <tok/s / TTFT>. **Decode:** <tok/s / ITL>. |

### Architecture & Dataflow

```text
┌────────────────┐     ┌────────────────────┐     ┌────────────────┐
│ Input / Prompt │ ──▶ │ Flagship Change    │ ──▶ │ Output / Gain  │
└────────────────┘     └────────────────────┘     └────────────────┘
```

<details>
<summary>Quick Start (Docker &amp; Static Tarball)</summary>

Docker (`ghcr.io/blivioniag/hix2:vX.Y.Z`) and static tarball (`hix2-vX.Y.Z-linux-x86_64-rdna.tar.gz`) commands; verify against `SHA256SUMS.txt`.

</details>

<details>
<summary>Included PRs (N)</summary>

* <PR title> by @<author> in https://github.com/BlivionIaG/hix2/pull/<num>

</details>

## Contributors

@BlivionIaG

**Full Changelog:** https://github.com/BlivionIaG/hix2/compare/vPREV...vX.Y.Z
````
