#ifndef HIX2_MISTRAL5_ABI_H
#define HIX2_MISTRAL5_ABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HIX2_M5_KV_BLOCK_SIZE                  16u
#define HIX2_M5_KV_MODE_FP16                   0u
#define HIX2_M5_KV_MODE_INT8_PER32             1u
#define HIX2_M5_WIDE_WRITE_GLP_ALLOW_ZERO_ALPHA 1u

struct Hix2Mistral5WideEmbedArgs {
    uint64_t tokens_va;
    uint64_t emb_va;
    uint64_t streams_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t num_streams;
    uint32_t vocab_start;
    uint32_t vocab_count;
    uint32_t pad;
};

struct Hix2Mistral5WideEmbedI8Args {
    uint64_t tokens_va;
    uint64_t row_i8_va;
    uint64_t row_scale_va;
    uint64_t streams_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t num_streams;
    uint32_t vocab_start;
    uint32_t vocab_count;
    uint32_t pad;
};

struct Hix2Mistral5WideReadNormArgs {
    uint64_t streams_va;
    uint64_t read_logit_va;
    uint64_t norm_w_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t num_streams;
    float eps;
};

struct Hix2Mistral5WideWriteArgs {
    uint64_t streams_va;
    uint64_t y0_va;
    uint64_t y1_va;
    uint64_t ret_logit_va;
    uint64_t write_logit_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t num_streams;
    float max_forget;
};

struct Hix2Mistral5WideWriteGlpArgs {
    uint64_t streams_va;
    uint64_t y0_va;
    uint64_t y1_va;
    uint64_t steer_y_va;
    uint64_t ret_logit_va;
    uint64_t write_logit_va;
    uint64_t tok_alphas_va;
    uint64_t tok_layer_masks_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t num_streams;
    uint32_t layer_idx;
    float alpha_default;
    float max_forget;
    uint32_t flags;
    uint32_t pad;
};

struct Hix2Mistral5ActArgs {
    uint64_t x_va;
    uint64_t out_va;
    uint32_t n_elems;
    float clamp_scale;
};

struct Hix2Mistral5GdpConvArgs {
    uint64_t qkv_io_va;
    uint64_t conv_w_va;
    uint64_t conv_state_io_va;
    uint32_t m_tokens;
    uint32_t channels;
    uint32_t update_state;
    uint32_t pad;
};

struct Hix2Mistral5GdpConvBankedArgs {
    uint64_t qkv_io_va;
    uint64_t conv_w_va;
    uint64_t conv_state_bank_vas[16];
    uint32_t m_tokens;
    uint32_t channels;
    uint32_t base_bank;
    uint32_t num_banks;
};

struct Hix2Mistral5GdpStepArgs {
    uint64_t q_va;
    uint64_t k_va;
    uint64_t v_va;
    uint64_t a_va;
    uint64_t b_va;
    uint64_t a_log_va;
    uint64_t dt_bias_va;
    uint64_t z_va;
    uint64_t norm_w_va;
    uint64_t state_io_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t num_heads;
    float l2_eps;
    float norm_eps;
    float q_scale;
    uint32_t update_state;
};

struct Hix2Mistral5GdpStepBankedArgs {
    uint64_t q_va;
    uint64_t k_va;
    uint64_t v_va;
    uint64_t a_va;
    uint64_t b_va;
    uint64_t a_log_va;
    uint64_t dt_bias_va;
    uint64_t z_va;
    uint64_t norm_w_va;
    uint64_t state_bank_vas[16];
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t num_heads;
    float l2_eps;
    float norm_eps;
    float q_scale;
    uint32_t base_bank;
    uint32_t num_banks;
    uint32_t pad;
};

struct Hix2Mistral5LayerNormArgs {
    uint64_t x_va;
    uint64_t w_va;
    uint64_t b_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    float eps;
    uint32_t pad;
};

struct Hix2Mistral5DsaKvCommitArgs {
    uint64_t k_in_va;
    uint64_t v_in_va;
    uint64_t idx_k_in_va;
    uint64_t k_cache_va;
    uint64_t v_cache_va;
    uint64_t idx_k_cache_va;
    uint64_t pos_ptr_va;
    uint64_t block_table_va;
    uint64_t ring_kv_va;
    uint64_t res_va;
    uint32_t m_tokens;
    uint32_t head_dim;
    uint32_t idx_dim;
    uint32_t max_seq_len;
    uint32_t kv_mode;
    uint32_t pos_imm;
};

struct Hix2Mistral5DsaIdxScoresArgs {
    uint64_t q_idx_va;
    uint64_t w_proj_va;
    uint64_t k_idx_cache_va;
    uint64_t scores_out_va;
    uint64_t q_start_ptr_va;
    uint64_t block_table_va;
    uint32_t m_tokens;
    uint32_t n_heads;
    uint32_t head_dim;
    uint32_t scores_stride;
    float scale;
    uint32_t q_start_imm;
    uint32_t kv_mode;
    uint32_t pad0;
};

struct Hix2Mistral5DsaIdxTopkArgs {
    uint64_t scores_va;
    uint64_t topk_ids_va;
    uint64_t q_start_ptr_va;
    uint32_t m_tokens;
    uint32_t scores_stride;
    uint32_t topk;
    uint32_t q_start_imm;
};

struct Hix2Mistral5DsaMqaDecodeArgs {
    uint64_t q_va;
    uint64_t k_cache_va;
    uint64_t v_cache_va;
    uint64_t topk_ids_va;
    uint64_t pos_ptr_va;
    uint64_t partial_va;
    uint64_t lse_va;
    uint64_t block_table_va;
    uint64_t host_kv_va;
    uint64_t res_va;
    uint32_t m_tokens;
    uint32_t n_q_heads;
    uint32_t head_dim;
    uint32_t num_splits;
    uint32_t topk;
    float scale;
    uint32_t pos_imm;
    uint32_t kv_mode;
};

struct Hix2Mistral5DsaMqaReduceArgs {
    uint64_t partial_va;
    uint64_t lse_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t n_q_heads;
    uint32_t head_dim;
    uint32_t num_splits;
};

struct Hix2Mistral5DsaMqaPrefillArgs {
    uint64_t q_va;
    uint64_t k_cache_va;
    uint64_t v_cache_va;
    uint64_t topk_ids_va;
    uint64_t out_va;
    uint64_t block_table_va;
    uint64_t host_kv_va;
    uint64_t res_va;
    uint32_t m_tokens;
    uint32_t q_start_pos;
    uint32_t n_q_heads;
    uint32_t head_dim;
    uint32_t topk;
    float scale;
    uint32_t kv_mode;
    uint32_t pad0;
};

struct Hix2Mistral5DsaKvResolveItem {
    uint64_t block_table_va;
    uint64_t topk_ids_va;
    uint64_t pos_ptr_va;
    uint32_t pos_start;
    uint32_t m_tokens;
    uint32_t topk;
    uint32_t pad0;
};

struct Hix2Mistral5DsaKvResolveArgs {
    uint64_t items_va;
    uint64_t res_va;
    uint64_t slot_block_va;
    uint64_t slot_state_va;
    uint64_t ctl_va;
    uint64_t miss_block_va;
    uint64_t miss_slot_va;
    uint32_t n_items;
    uint32_t n_blocks;
    uint32_t n_slots;
    uint32_t pad0;
};

struct Hix2Mistral5DsaKvCopyMissesArgs {
    uint64_t ctl_va;
    uint64_t miss_block_va;
    uint64_t miss_slot_va;
    uint64_t host_kv_va;
    uint64_t ring_kv_va;
    uint32_t kv_block_bytes;
    uint32_t n_blocks;
    uint32_t n_slots;
    uint32_t pad0;
};

struct Hix2Mistral5RouterArgs {
    uint64_t logits_va;
    uint64_t biases_va;
    uint64_t ids_va;
    uint64_t weights_va;
    uint32_t m_tokens;
    uint32_t num_experts;
    uint32_t top_k;
    float routed_scale;
};

struct Hix2Mistral5MoeSortArgs {
    uint64_t router_ids_va;
    uint64_t sorted_ids_va;
    uint64_t expert_ids_va;
    uint64_t num_tokens_post_padded_va;
    uint32_t m_tokens;
    uint32_t top_k;
    uint32_t num_experts;
    uint32_t tile_bm;
};

struct Hix2Mistral5MoeReduceArgs {
    uint64_t slot_out_va;
    uint64_t weights_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t top_k;
    uint32_t dim;
    uint32_t mul_weights;
};

struct Hix2Mistral5MtpPrepArgs {
    uint64_t hidden_va;
    uint64_t embed_va;
    uint64_t norm_h_va;
    uint64_t norm_e_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    float eps;
    uint32_t swap_order;
};

struct Hix2Mistral5RmsNormAddArgs {
    uint64_t x_va;
    uint64_t add0_va;
    uint64_t add1_va;
    uint64_t norm_w_va;
    uint64_t out_res_va;
    uint64_t out_norm_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    float eps;
    uint32_t pad;
};

struct Hix2Mistral5GdpConv3Args {
    uint64_t q_in_va;
    uint64_t k_in_va;
    uint64_t v_in_va;
    uint64_t q_out_va;
    uint64_t k_out_va;
    uint64_t v_out_va;
    uint64_t q_w_va;
    uint64_t k_w_va;
    uint64_t v_w_va;
    uint64_t q_state_va;
    uint64_t k_state_va;
    uint64_t v_state_va;
    uint32_t m_tokens;
    uint32_t q_channels;
    uint32_t k_channels;
    uint32_t v_channels;
    uint32_t chunk_t;
    uint32_t update_state;
};

struct Hix2Mistral5GdpPrepArgs {
    uint64_t q_conv_va;
    uint64_t k_conv_va;
    uint64_t a_va;
    uint64_t b_va;
    uint64_t a_log_va;
    uint64_t dt_bias_va;
    uint64_t qk_norm_out_va;
    uint64_t meta_out_va;
    uint32_t m_tokens;
    uint32_t num_heads;
    float l2_eps;
    float q_scale;
};

struct Hix2Mistral5GdpStepPrefillArgs {
    uint64_t qk_norm_va;
    uint64_t meta_va;
    uint64_t v_va;
    uint64_t state_io_va;
    uint64_t y_raw_va;
    uint32_t m_tokens;
    uint32_t num_heads;
    uint32_t update_state;
    uint32_t pad;
};

struct Hix2Mistral5GdpNormGateArgs {
    uint64_t y_raw_va;
    uint64_t z_va;
    uint64_t norm_w_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t num_heads;
    float norm_eps;
    uint32_t pad;
};

struct Hix2Mistral5EmbedInjectArgs {
    uint64_t vis_emb_va;
    uint64_t vis_pos_va;
    uint64_t streams_va;
    uint32_t n_vis;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t num_streams;
};

struct Hix2Mistral5Nv12ToRgbArgs {
    uint64_t y_va;
    uint64_t uv_va;
    uint64_t rgb_va;
    uint32_t width;
    uint32_t height;
    uint32_t y_pitch;
    uint32_t uv_pitch;
    uint32_t is_gray;
    uint32_t pad;
};

struct Hix2Mistral5ResizeHArgs {
    uint64_t rgb_va;
    uint64_t tmp_va;
    uint32_t src_w;
    uint32_t src_h;
    uint32_t dst_w;
    uint32_t pad;
};

struct Hix2Mistral5ResizeVPatchifyArgs {
    uint64_t tmp_va;
    uint64_t out_patches_va;
    uint32_t src_w;
    uint32_t src_h;
    uint32_t dst_w;
    uint32_t dst_h;
    uint32_t patch_size;
    uint32_t patch_k_pad;
    float mean[3];
    float inv_std[3];
};

struct Hix2Mistral5VitRmsNormArgs {
    uint64_t x_va;
    uint64_t w_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t dim;
    float eps;
    uint32_t flags; // bit0: in_f32, bit1: out_f32, bit2: cast f32->f16
};

struct Hix2Mistral5VitGemmArgs {
    uint64_t a_va;
    uint64_t w_va;
    uint64_t c_va;
    uint64_t res_va;
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t lda;
    uint32_t ldw;
    uint32_t ldc;
    uint32_t epilogue_kind; // 0: plain f16, 1: res_add f16, 2: gelu_tanh, 3: gelu_erf, 4: res_add f32, 5: plain f32
    uint32_t pad;
};

struct Hix2Mistral5VitQkvRopeArgs {
    uint64_t qkv_va;
    uint32_t m_patches;
    uint32_t grid_w;
    uint32_t n_heads;
    uint32_t head_dim;
    uint32_t qkv_stride;
    float rope_theta;
};

struct Hix2Mistral5VitAttnArgs {
    uint64_t qkv_va;
    uint64_t out_va;
    uint32_t m_patches;
    uint32_t n_heads;
    uint32_t head_dim;
    uint32_t qkv_stride;
    float scale;
    uint32_t pad;
};

struct Hix2Mistral5VitSwigluArgs {
    uint64_t gate_up_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t inter_dim;
};

struct Hix2Mistral5VitPatchMergeArgs {
    uint64_t x_va;
    uint64_t out_va;
    uint32_t grid_h;
    uint32_t grid_w;
    uint32_t merge_size;
    uint32_t hidden_size;
};

struct Hix2Mistral5WideReadNormFwhtArgs {
    uint64_t streams_va;
    uint64_t read_logit_va;
    uint64_t norm_w_va;
    uint64_t out_f16_va;
    uint64_t out_i8_va;
    uint64_t out_sc_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t num_streams;
    uint32_t col_off;
    uint32_t seed;
    float eps;
};

struct Hix2Mistral5GdpConvBatchArgs {
    uint64_t q_io_va;
    uint64_t k_io_va;
    uint64_t v_io_va;
    uint64_t q_w_va;
    uint64_t k_w_va;
    uint64_t v_w_va;
    uint64_t q_state_vas[8];
    uint64_t k_state_vas[8];
    uint64_t v_state_vas[8];
    uint64_t q_state1_vas[8];
    uint64_t k_state1_vas[8];
    uint64_t v_state1_vas[8];
    uint64_t q_state2_vas[8];
    uint64_t k_state2_vas[8];
    uint64_t v_state2_vas[8];
    uint64_t q_state3_vas[8];
    uint64_t k_state3_vas[8];
    uint64_t v_state3_vas[8];
    uint32_t tok_offs[8];
    uint32_t seq_ms[8];
    uint32_t n_seqs;
    uint32_t q_channels;
    uint32_t k_channels;
    uint32_t v_channels;
    uint32_t update_state;
    uint32_t banked_mode;
};

struct Hix2Mistral5GdpStepSplitArgs {
    uint64_t q_va;
    uint64_t k_va;
    uint64_t v_va;
    uint64_t a_va;
    uint64_t b_va;
    uint64_t a_log_va;
    uint64_t dt_bias_va;
    uint64_t state_src_vas[8];
    uint64_t state_dst_vas[16];
    uint64_t y_raw_va;
    uint32_t tok_offs[8];
    uint32_t seq_ms[8];
    uint32_t n_seqs;
    uint32_t num_heads;
    uint32_t update_state;
    uint32_t banked_mode;
    float l2_eps;
    float q_scale;
};

struct Hix2Mistral5DsaKvCommitRkvArgs {
    struct Hix2Mistral5DsaKvCommitArgs base;
    uint64_t side_slot_va;   /* optional exact FP16 [S4+W32] side-slot + u32 tags; 0 => disabled */
    uint32_t side_sink_rows; /* 0..4 */
    uint32_t side_win_cap;   /* 0..32 */
};

struct Hix2Mistral5DsaMqaDecodeRkvArgs {
    struct Hix2Mistral5DsaMqaDecodeArgs base;
    uint64_t side_slot_va;
    uint32_t side_sink_rows;
    uint32_t side_win_cap;
};

struct Hix2Mistral5DsaMqaPrefillRkvArgs {
    struct Hix2Mistral5DsaMqaPrefillArgs base;
    uint64_t side_slot_va;
    uint32_t side_sink_rows;
    uint32_t side_win_cap;
};

#ifdef __cplusplus
static_assert(sizeof(struct Hix2Mistral5DsaKvCommitRkvArgs) == 120, "Hix2Mistral5DsaKvCommitRkvArgs size");
static_assert(sizeof(struct Hix2Mistral5DsaMqaDecodeRkvArgs) == 128, "Hix2Mistral5DsaMqaDecodeRkvArgs size");
static_assert(sizeof(struct Hix2Mistral5DsaMqaPrefillRkvArgs) == 112, "Hix2Mistral5DsaMqaPrefillRkvArgs size");
}
#endif

#endif /* HIX2_MISTRAL5_ABI_H */
