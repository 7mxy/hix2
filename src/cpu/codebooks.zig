/// Normative HI2 v4.1 Lloyd-Max unit Gaussian FP16 levels (ascending order),
/// exact bit-for-bit match to `hi2/format_v4.py`.
pub const GAUSS_LM_2 = [4]u16{ 0xbe0b, 0xb73f, 0x373f, 0x3e0b };
pub const GAUSS_LM_3 = [8]u16{ 0xc04e, 0xbd60, 0xba0c, 0xb3d8, 0x33d8, 0x3a0c, 0x3d60, 0x404e };
pub const GAUSS_LM_4 = [16]u16{
    0xc177, 0xc023, 0xbe78, 0xbd06, 0xbb89, 0xb940, 0xb635, 0xb01b,
    0x301b, 0x3635, 0x3940, 0x3b89, 0x3d06, 0x3e78, 0x4023, 0x4177,
};

/// Normative symmetric uniform FP16 levels (ascending order),
/// exact bit-for-bit match to `hi2/format_v4.py`.
pub const UNIFORM_SYM_2 = [4]u16{ 0xbdf9, 0xb7f7, 0x37f7, 0x3df9 };
pub const UNIFORM_SYM_3 = [8]u16{ 0xc01a, 0xbddc, 0xbb08, 0xb4b0, 0x34b0, 0x3b08, 0x3ddc, 0x401a };
pub const UNIFORM_SYM_4 = [16]u16{
    0xc107, 0xc05c, 0xbf60, 0xbe09, 0xbcb1, 0xbab4, 0xb806, 0xb15d,
    0x315d, 0x3806, 0x3ab4, 0x3cb1, 0x3e09, 0x3f60, 0x405c, 0x4107,
};

/// Normative HI2 v5.0 signed `int8` Lloyd-Max N(0,1) codebooks (ascending logical code order).
pub const GAUSS_LM_I8_2 = [4]i8{ -127, -48, 48, 127 };
pub const GAUSS_LM_I8_3 = [8]i8{ -127, -79, -46, -15, 15, 46, 79, 127 };
pub const GAUSS_LM_I8_4 = [16]i8{
    -127, -99, -77, -60, -45, -32, -19, -6,
    6,    19,  32,  45,  60,  77,  99,  127,
};

/// Canonical GGML IQ4_NL / IQ4_XS 4-bit non-linear int8 codebook (`kvalues_iq4nl`).
pub const KVALUES_IQ4NL = [16]i8{
    -127, -104, -83, -65, -49, -35, -22, -10,
    1,    13,   25,  38,  53,  69,  89,  113,
};
