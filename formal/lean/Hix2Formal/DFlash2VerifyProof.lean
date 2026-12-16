import Std.Tactic.BVDecide
import Hix2Formal.Wave32Model

/-!
# DFlash2 Verify Megakernel (`MaxM = 8`) & Prefill Window Proof

Formalizes and proves the structural and indexing invariants added for Track 1
DFlash2 TP=4 verification (`HIX2_QWEN4_VERIFY_MAX_M = 8u`):
1. 8-bank verification ring injectivity and rollback bank equivalence (`(base + n_acc) % 8`)
2. 64-bit `slot_pack` 5-bit x 8-token non-aliasing and exact round-trip (`8 * 5 = 40 <= 64`)
3. 64-bit `xrp`/`orp` 8-bit x 8-token MoE index packing (`top_k <= 16 -> pid < 128 < 256`, `8 * 8 = 64`)
4. `Hix2Qwen4VerifyStepPacket` exact 64B cacheline split and 128B total size
5. `sliding_window` prefill capture boundary safety (`kp >= win_start` preserves all draft attention keys)
-/

namespace Hix2Formal.DFlash2Verify

/-! ## 1. 8-Bank Ring Injectivity & Rollback Safety -/

def kVerifyBanks : Nat := 8

def verifyBankIdx (base t : Nat) : Nat :=
  (base + t) % kVerifyBanks

theorem verifyBankIdx_injective {base t1 t2 : Nat}
    (ht1 : t1 < kVerifyBanks) (ht2 : t2 < kVerifyBanks)
    (heq : verifyBankIdx base t1 = verifyBankIdx base t2) : t1 = t2 := by
  unfold verifyBankIdx kVerifyBanks at *
  omega

theorem rollbackBank_matches_last_accepted (base n_acc m_tokens : Nat)
    (_h_acc : n_acc < m_tokens) (_hm : m_tokens ≤ kVerifyBanks) :
    (base + n_acc) % kVerifyBanks = verifyBankIdx base n_acc :=
  rfl

/-! ## 2. 64-bit `slot_pack` (5 bits x 8 tokens) Round-Trip -/

def packSlot5 (s0 s1 s2 s3 s4 s5 s6 s7 : BitVec 64) : BitVec 64 :=
  s0 |||
  (s1 <<< 5) |||
  (s2 <<< 10) |||
  (s3 <<< 15) |||
  (s4 <<< 20) |||
  (s5 <<< 25) |||
  (s6 <<< 30) |||
  (s7 <<< 35)

def unpackSlot5 (p : BitVec 64) (t : Nat) : BitVec 64 :=
  (p >>> (t * 5)) &&& 0x1F#64

theorem packSlot5_bits_fit : 8 * 5 ≤ 64 := by decide

theorem packSlot5_roundtrip (s0 s1 s2 s3 s4 s5 s6 s7 : BitVec 64)
    (h0 : s0 < 32#64) (h1 : s1 < 32#64) (h2 : s2 < 32#64) (h3 : s3 < 32#64)
    (h4 : s4 < 32#64) (h5 : s5 < 32#64) (h6 : s6 < 32#64) (h7 : s7 < 32#64) :
    unpackSlot5 (packSlot5 s0 s1 s2 s3 s4 s5 s6 s7) 0 = s0 ∧
    unpackSlot5 (packSlot5 s0 s1 s2 s3 s4 s5 s6 s7) 1 = s1 ∧
    unpackSlot5 (packSlot5 s0 s1 s2 s3 s4 s5 s6 s7) 2 = s2 ∧
    unpackSlot5 (packSlot5 s0 s1 s2 s3 s4 s5 s6 s7) 3 = s3 ∧
    unpackSlot5 (packSlot5 s0 s1 s2 s3 s4 s5 s6 s7) 4 = s4 ∧
    unpackSlot5 (packSlot5 s0 s1 s2 s3 s4 s5 s6 s7) 5 = s5 ∧
    unpackSlot5 (packSlot5 s0 s1 s2 s3 s4 s5 s6 s7) 6 = s6 ∧
    unpackSlot5 (packSlot5 s0 s1 s2 s3 s4 s5 s6 s7) 7 = s7 := by
  unfold unpackSlot5 packSlot5
  bv_decide

/-! ## 3. 8-bit MoE `unpack8` Non-Overflow & Packing (`MaxM <= 8, top_k <= 16`) -/

theorem moe_pair_id_fits_u8 (tok top_k k : Nat)
    (ht : tok < 8) (htk : top_k ≤ 16) (hk : k < top_k) :
    tok * top_k + k < 256 := by
  have h_mul : tok * top_k ≤ 7 * 16 := Nat.mul_le_mul (by omega) htk
  omega

def packU8x8 (v0 v1 v2 v3 v4 v5 v6 v7 : BitVec 64) : BitVec 64 :=
  v0 |||
  (v1 <<< 8) |||
  (v2 <<< 16) |||
  (v3 <<< 24) |||
  (v4 <<< 32) |||
  (v5 <<< 40) |||
  (v6 <<< 48) |||
  (v7 <<< 56)

def unpackU8x8 (p : BitVec 64) (t : Nat) : BitVec 64 :=
  (p >>> (t * 8)) &&& 0xFF#64

theorem packU8x8_roundtrip (v0 v1 v2 v3 v4 v5 v6 v7 : BitVec 64)
    (h0 : v0 < 256#64) (h1 : v1 < 256#64) (h2 : v2 < 256#64) (h3 : v3 < 256#64)
    (h4 : v4 < 256#64) (h5 : v5 < 256#64) (h6 : v6 < 256#64) (h7 : v7 < 256#64) :
    unpackU8x8 (packU8x8 v0 v1 v2 v3 v4 v5 v6 v7) 0 = v0 ∧
    unpackU8x8 (packU8x8 v0 v1 v2 v3 v4 v5 v6 v7) 1 = v1 ∧
    unpackU8x8 (packU8x8 v0 v1 v2 v3 v4 v5 v6 v7) 2 = v2 ∧
    unpackU8x8 (packU8x8 v0 v1 v2 v3 v4 v5 v6 v7) 3 = v3 ∧
    unpackU8x8 (packU8x8 v0 v1 v2 v3 v4 v5 v6 v7) 4 = v4 ∧
    unpackU8x8 (packU8x8 v0 v1 v2 v3 v4 v5 v6 v7) 5 = v5 ∧
    unpackU8x8 (packU8x8 v0 v1 v2 v3 v4 v5 v6 v7) 6 = v6 ∧
    unpackU8x8 (packU8x8 v0 v1 v2 v3 v4 v5 v6 v7) 7 = v7 := by
  unfold unpackU8x8 packU8x8
  bv_decide

/-! ## 4. `Hix2Qwen4VerifyStepPacket` Cacheline Split Invariants -/

def packetCl0Bytes : Nat := 8 + 4 + 4 + 4 + 1 + 1 + 1 + 1 + 4 + 4 + 8 * 4
def packetCl1Bytes : Nat := 8 + 8 * 4 + 3 * 4 + 8 + 4

theorem verify_packet_cl0_eq_64 : packetCl0Bytes = 64 := by decide
theorem verify_packet_total_eq_128 : packetCl0Bytes + packetCl1Bytes = 128 := by decide

/-! ## 5. DFlash2 Prefill Window Capture Safety -/

def windowStart (prompt_len window_size : Nat) : Nat :=
  prompt_len - window_size

theorem prefill_skip_preserves_window_keys
    (prompt_len window_size pos_start m_tokens kp : Nat)
    (_h_pos : prompt_len ≤ pos_start)
    (_h_m : 0 < m_tokens)
    (h_win : pos_start + m_tokens - window_size ≤ kp) :
    windowStart prompt_len window_size ≤ kp := by
  unfold windowStart
  omega

end Hix2Formal.DFlash2Verify
