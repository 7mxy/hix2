//! Backward-compatible re-export of unified GGML quantization module for legacy callers.
const ggml = @import("ggml_quant.zig");

pub const ROW_GROUP = ggml.ROW_GROUP;
pub const IQ4_NL_BLOCK_ELEMS = ggml.IQ4_NL_BLOCK_ELEMS;
pub const IQ4_NL_BLOCK_BYTES = ggml.IQ4_NL_BLOCK_BYTES;
pub const IQ4_XS_BLOCK_ELEMS = ggml.IQ4_XS_BLOCK_ELEMS;
pub const IQ4_XS_BLOCK_BYTES = ggml.IQ4_XS_BLOCK_BYTES;
pub const KVALUES_IQ4NL = ggml.KVALUES_IQ4NL;
pub const CB4_IQ4NL_WORDS = ggml.CB4_IQ4NL_WORDS;

pub const Iq4Kind = ggml.GgmlKind;
pub const RepackedIq4Slice = ggml.RepackedGgmlSlice;

pub const f16BitsToF32 = ggml.f16BitsToF32;
pub const f32ToF16Bits = ggml.f32ToF16Bits;
pub const dequantRowIq4Nl = ggml.dequantRowIq4Nl;
pub const dequantRowIq4Xs = ggml.dequantRowIq4Xs;
pub const quantizeRowIq4Nl = ggml.quantizeRowIq4Nl;
pub const quantizeRowIq4Xs = ggml.quantizeRowIq4Xs;
pub const repackFromGgufTensor = ggml.repackFromGgufTensor;
pub const dequantRepackedToF32 = ggml.dequantRepackedToF32;
pub const quantizeActPer32Cpu = ggml.quantizeActPer32Cpu;
pub const refGemmA8F64 = ggml.refGemmA8F64;
pub const refGemmExactF64 = ggml.refGemmExactF64;

pub fn repackIq4Nl(allocator: anytype, raw: []const u8, r_total: u32, k_cols: u32) !RepackedIq4Slice {
    return ggml.repack(allocator, .iq4_nl, raw, r_total, k_cols);
}

pub fn repackIq4Xs(allocator: anytype, raw: []const u8, r_total: u32, k_cols: u32) !RepackedIq4Slice {
    return ggml.repack(allocator, .iq4_xs, raw, r_total, k_cols);
}
