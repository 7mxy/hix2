import Hix2Formal.Wave32Model

/-!
# HIX2-KIR Zero-Eager Decode Graph Execution Proofs

Formalizes and proves the structural graph-only decode and AQL command-graph
patching invariants introduced across `src/hal/aql_graph.zig`, `src/hal/kfd_aql.zig`,
`src/cli/serve.zig`, and `tools/kir/graph_contract.zig`:
1. `ServeDecodePath` / `GraphCaptureSink` non-eager dispatch (`serve_decode_never_eager`,
   `strict_sink_rejects_ungoverned_eager`, `strict_sink_rejects_empty_capture`)
2. 64-byte aligned kernarg slab allocation & `PatchSlot` bounds safety
3. Patched AQL graph replay system-scope acquire and wraparound ring non-overwrite
-/

namespace Hix2Formal.GraphExec

/-! ## 1. Structural Zero-Eager Decode Gate (`GraphCaptureSink` & `ServeDecodePath`) -/

inductive GraphCaptureMode where
  | strictZeroEager
  | allowEagerFallback
  deriving DecidableEq, Repr

inductive DecodeDispatchMode where
  | eagerSubmit
  | aqlGraphReplay
  | persistentMegakernel
  deriving DecidableEq, Repr

inductive ServeDecodePath where
  | persistentMegakernel (workerId maxBatch : Nat)
  | aqlGraphReplay (packetCount : Nat) (capturedNew : Bool)
  deriving DecidableEq, Repr

def ServeDecodePath.dispatchMode : ServeDecodePath → DecodeDispatchMode
  | .persistentMegakernel _ _ => .persistentMegakernel
  | .aqlGraphReplay _ _ => .aqlGraphReplay

def ServeDecodePath.isZeroEager (p : ServeDecodePath) : Bool :=
  p.dispatchMode != .eagerSubmit

structure GraphCaptureSink where
  mode : GraphCaptureMode
  canUseGraph : Bool
  usedMegakernel : Bool
  replayed : Bool
  packetCount : Nat
  fallbackCount : Nat
  deriving DecidableEq, Repr

def initSink (mode : GraphCaptureMode) (canUseGraph : Bool) : Option GraphCaptureSink :=
  if mode == .strictZeroEager && !canUseGraph then
    none
  else
    some {
      mode := mode
      canUseGraph := canUseGraph
      usedMegakernel := false
      replayed := false
      packetCount := 0
      fallbackCount := 0
    }

def forMegakernel (workerId maxBatch : Nat) : ServeDecodePath :=
  .persistentMegakernel workerId maxBatch

def markReplayed (s : GraphCaptureSink) (packets _fallbacks : Nat) (capturedNew : Bool) :
    Option ServeDecodePath :=
  if s.mode == .strictZeroEager && packets == 0 then
    none
  else
    some (.aqlGraphReplay packets capturedNew)

def resolveServeDecodePath (s : GraphCaptureSink) (workerId maxBatch : Nat) :
    Option ServeDecodePath :=
  if s.usedMegakernel then
    some (.persistentMegakernel workerId maxBatch)
  else if s.replayed then
    some (.aqlGraphReplay s.packetCount false)
  else
    none

theorem serve_decode_never_eager (p : ServeDecodePath) :
    p.dispatchMode ≠ .eagerSubmit ∧ p.isZeroEager = true := by
  cases p <;> simp [ServeDecodePath.dispatchMode, ServeDecodePath.isZeroEager]

theorem strict_sink_rejects_ungoverned_eager :
    initSink .strictZeroEager false = none := by
  rfl

theorem strict_sink_rejects_empty_capture (s : GraphCaptureSink)
    (hmode : s.mode = .strictZeroEager) (c : Bool) :
    markReplayed s 0 0 c = none := by
  simp [markReplayed, hmode]

theorem strict_sink_rejects_fallback_only (s : GraphCaptureSink)
    (hmode : s.mode = .strictZeroEager) (fallbacks : Nat) (c : Bool) :
    markReplayed s 0 fallbacks c = none := by
  simp [markReplayed, hmode]

theorem strict_resolve_requires_megakernel_or_replay (s : GraphCaptureSink)
    (w m : Nat) (hno : s.usedMegakernel = false) (hnr : s.replayed = false) :
    resolveServeDecodePath s w m = none := by
  simp [resolveServeDecodePath, hno, hnr]

/-! ## 2. Kernarg Slab Alignment & `PatchSlot` Bounds (`src/hal/aql_graph.zig`) -/

def alignUp64 (x : Nat) : Nat :=
  ((x + 63) / 64) * 64

theorem alignUp64_ge (x : Nat) : x ≤ alignUp64 x := by
  unfold alignUp64
  omega

theorem alignUp64_mod (x : Nat) : alignUp64 x % 64 = 0 := by
  unfold alignUp64
  omega

theorem kernarg_alloc_aligned_and_in_bounds (pos sz cap : Nat)
    (hpos : pos % 64 = 0) (hfit : pos + alignUp64 sz ≤ cap) :
    pos % 64 = 0 ∧ pos + sz ≤ cap ∧ (pos + alignUp64 sz) % 64 = 0 := by
  have hge := alignUp64_ge sz
  have hmod := alignUp64_mod sz
  refine ⟨hpos, by omega, ?_⟩
  omega

inductive PatchKind where
  | posU32
  | seqLenU32
  | lastPosU32
  | randF32
  | pleEVaU64
  | baseBankU32
  | ropeDeltaI32
  | tokU32
  | tempF32
  | topPF32
  | topKU32
  | yVaU64
  | uvVaU64
  deriving DecidableEq, Repr

def patchByteSize : PatchKind → Nat
  | .pleEVaU64 | .yVaU64 | .uvVaU64 => 8
  | _ => 4

theorem patch_slot_in_bounds (lastKaOff fieldOff cap : Nat) (k : PatchKind)
    (hfit : lastKaOff + fieldOff + patchByteSize k ≤ cap) :
    lastKaOff + fieldOff + patchByteSize k ≤ cap ∧
      (patchByteSize k = 4 ∨ patchByteSize k = 8) := by
  refine ⟨hfit, ?_⟩
  cases k <;> simp [patchByteSize]

/-! ## 3. Patched AQL Replay Acquire & Ring Wrap Non-Overwrite (`kfd_aql.zig`) -/

def replayNeedsSysAcquire (patchesCount : Nat) (explicitSysAcq : Bool) : Bool :=
  explicitSysAcq || (patchesCount > 0)

theorem replay_system_acquire_when_patched (n : Nat) (hn : n > 0) (e : Bool) :
    replayNeedsSysAcquire n e = true := by
  unfold replayNeedsSysAcquire
  have hgt : decide (n > 0) = true := decide_eq_true hn
  simp [hgt]

theorem ring_wrap_write_no_overwrite (r w cap : Nat)
    (hcap : 0 < cap) (hwrite : r ≤ w) (hlt : w - r < cap)
    (heq : w % cap = r % cap) : w = r := by
  have h1 : w = r + (w - r) := by omega
  rw [h1, Nat.add_mod, Nat.mod_eq_of_lt hlt] at heq
  have hr : r % cap < cap := Nat.mod_lt r hcap
  by_cases hsum : r % cap + (w - r) < cap
  · rw [Nat.mod_eq_of_lt hsum] at heq
    omega
  · have hge : cap ≤ r % cap + (w - r) := by omega
    have hsub : r % cap + (w - r) - cap < cap := by omega
    rw [Nat.mod_eq_sub_mod hge, Nat.mod_eq_of_lt hsub] at heq
    omega

end Hix2Formal.GraphExec
