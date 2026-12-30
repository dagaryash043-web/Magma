"""
Magma v2 — Ultra-Tuned AMD RDNA3 (gfx1100 Wave32) Compute Kernels

Key RDNA3 hardware optimizations:
  1. 128-bit coalesced uint4 (global_load_b128) Q4_K loads (144B is 16-byte aligned!)
     with 4 superblocks/wave MLP (8 lanes read all 128B of qs in ONE wave txn!)
  2. Hardware v_dot4_i32_iu8 (__builtin_amdgcn_sudot4) on BOTH Q4_K (u8*i8) AND Q6_K (i8*i8!)
  3. 3x uint32 scale header loads for Q4_K (zero byte-by-byte scale loads!)
  4. Fused Q + K + V projection kernel (saturates all 96 CUs even for tiny KV heads!)
  5. Fused Gate + Up + SiLU (SwiGLU) with uint4 b128 loads (zero intermediate buffers!)
  6. Fast GQA Flash-Decode using hardware v_exp_f32 (exp2f) + 256-thread / 8-wave split
  7. Vectorized float4 RMSNorm + Residual Add + Q8_1 quantize
  8. Aligned ushort/uint Q6_K loads + nr1/nr2 autotuning for FFN down & LM head
  9. Device-pointer dynamic tok/pos args for full 36-layer HIP Graph capture
"""

KERNEL_SOURCE = r'''
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// RoPE and causal masks use absolute positions. Only the storage offset wraps.
// For a non-power-of-two full cache position is always below capacity.
static inline size_t kv_slot(int pos, int capacity) {
    return (size_t)(pos < capacity ? pos : (pos & (capacity - 1)));
}

// ---- Low-level RDNA3 Wave32 helpers ----
static inline uint wid_x(void)   { return __builtin_amdgcn_workgroup_id_x(); }
static inline uint wid_y(void)   { return __builtin_amdgcn_workgroup_id_y(); }
static inline uint lid_x(void)   { return __builtin_amdgcn_workitem_id_x(); }
static inline void wg_sync(void) { __builtin_amdgcn_s_barrier(); }

static inline float f16_to_f32(ushort h) { return (float)as_half(h); }

// Fast aligned loads (144B Q4_K is 16B aligned; 210B Q6_K is 2B aligned!)
static inline ushort load_u16_a2(__global const uchar* p) {
    return *(__global const ushort*)p;
}

static inline uint load_u32_a4(__global const uchar* p) {
    return *(__global const uint*)p;
}

// Fast Wave32 butterfly reductions via ds_bpermute (zero LDS!)
static inline float wave32_sum(float v) {
    uint lane = lid_x() & 31u;
    v += as_float(__builtin_amdgcn_ds_bpermute((int)((lane ^ 16u) << 2), as_int(v)));
    v += as_float(__builtin_amdgcn_ds_bpermute((int)((lane ^  8u) << 2), as_int(v)));
    v += as_float(__builtin_amdgcn_ds_bpermute((int)((lane ^  4u) << 2), as_int(v)));
    v += as_float(__builtin_amdgcn_ds_bpermute((int)((lane ^  2u) << 2), as_int(v)));
    v += as_float(__builtin_amdgcn_ds_bpermute((int)((lane ^  1u) << 2), as_int(v)));
    return v;
}

static inline float wave32_max(float v) {
    uint lane = lid_x() & 31u;
    float o;
    o = as_float(__builtin_amdgcn_ds_bpermute((int)((lane ^ 16u) << 2), as_int(v))); v = v > o ? v : o;
    o = as_float(__builtin_amdgcn_ds_bpermute((int)((lane ^  8u) << 2), as_int(v))); v = v > o ? v : o;
    o = as_float(__builtin_amdgcn_ds_bpermute((int)((lane ^  4u) << 2), as_int(v))); v = v > o ? v : o;
    o = as_float(__builtin_amdgcn_ds_bpermute((int)((lane ^  2u) << 2), as_int(v))); v = v > o ? v : o;
    o = as_float(__builtin_amdgcn_ds_bpermute((int)((lane ^  1u) << 2), as_int(v))); v = v > o ? v : o;
    return v;
}

static inline float fast_rsqrt(float x) {
    return __builtin_amdgcn_rsqf(x);
}

// Hardware v_exp_f32 (log2(e) = 1.4426950408889634f)
static inline float fast_exp2(float x) {
    return __builtin_exp2f(x);
}

static inline float fast_exp(float x) {
    return __builtin_exp2f(x * 1.44269504f);
}

static inline float fast_silu(float x) {
    return x / (1.0f + __builtin_exp2f(-x * 1.44269504f));
}

// Hardware RDNA3 v_dot4_i32_iu8:
//   dot4_ui(a_u8x4, b_i8x4, c) : unsigned 4B * signed 4B (exact for Q4_K * Q8_1!)
//   dot4_ii(a_i8x4, b_i8x4, c) : signed   4B * signed 4B (exact for Q6_K * Q8_1!)
static inline int dot4_ui(uint a, int b, int c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(0, (int)a, 1, b, c, 0);
#else
    uchar4 va = as_uchar4(a); char4 vb = as_char4(b);
    return c + (int)va.x*(int)vb.x + (int)va.y*(int)vb.y + (int)va.z*(int)vb.z + (int)va.w*(int)vb.w;
#endif
}

static inline int dot4_ii(int a, int b, int c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(1, a, 1, b, c, 0);
#else
    char4 va = as_char4(a); char4 vb = as_char4(b);
    return c + (int)va.x*(int)vb.x + (int)va.y*(int)vb.y + (int)va.z*(int)vb.z + (int)va.w*(int)vb.w;
#endif
}

static inline float wg256_sum(float v, __local float* smem) {
    uint tid = lid_x();
    uint wave = tid >> 5;
    uint lane = tid & 31u;
    v = wave32_sum(v);
    if (lane == 0u) smem[wave] = v;
    wg_sync();
    float s = (lane < 8u) ? smem[lane] : 0.0f;
    if (wave == 0u) {
        s = wave32_sum(s);
        if (lane == 0u) smem[0] = s;
    }
    wg_sync();
    float out = smem[0];
    wg_sync();
    return out;
}

// 1024-thread (32-wave) single-WG reduction for large hidden dims (n=2048..8192 -> 2..8 VGPRs/lane!)
static inline float wg1024_sum(float v, __local float* smem) {
    uint tid = lid_x();
    uint wave = tid >> 5;
    uint lane = tid & 31u;
    v = wave32_sum(v);
    if (lane == 0u) smem[wave] = v;
    wg_sync();
    if (wave == 0u) {
        float s = wave32_sum(smem[lane]);
        if (lane == 0u) smem[0] = s;
    }
    wg_sync();
    float out = smem[0];
    wg_sync();
    return out;
}

// Q8_1 quantized activation block: 40 bytes = { float d, float s, char qs[32] }
typedef struct {
    float d;
    float s;
    char qs[32];
} block_q8_1;

static inline char q8_round(float v) {
    int qi = (int)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
    if (qi > 127) qi = 127;
    if (qi < -127) qi = -127;
    return (char)qi;
}

// Branchless register-only Q4_K scale/min decoder from 3 loaded uint32 words!
// Returns sc = scale for sub-block j in 0..7, m = min for sub-block j in 0..7.
static inline void decode_k4_scale_min(uint j, uint s0, uint s1, uint s2, uint* sc_out, uint* m_out) {
    if (j < 4u) {
        uint sh = j * 8u;
        *sc_out = (s0 >> sh) & 63u;
        *m_out  = (s1 >> sh) & 63u;
    } else {
        uint sh4 = (j - 4u) * 8u;
        uint b_hi = (s2 >> sh4) & 255u;
        uint b_d  = (s0 >> sh4) & 255u;
        uint b_m  = (s1 >> sh4) & 255u;
        *sc_out = (b_hi & 0x0Fu) | ((b_d >> 6) << 4);
        *m_out  = (b_hi >> 4)    | ((b_m >> 6) << 4);
    }
}

// Fast 128-bit Q4_K dot product for 1/4 wave (8 lanes = 1 full superblock = 256 weights!):
//   lane_q in 0..7: reads ONE uint4 (16 bytes) at qs[lane_q * 16]!
//   Wait: Q4_K stores chunk c (c=0..3) at qs[32*c .. 32*c+31], so:
//     c  = lane_q >> 1  (0..3, which 64-weight pair)
//     hi = lane_q & 1   (0: bytes 0..15, 1: bytes 16..31)
//   Then 1 single uint4 load gets ALL 16 bytes -> 4x dot4_ui low + 4x dot4_ui high!
static inline float dot_q4k_q8_1_lane16(__global const uchar* blk,
                                        __global const block_q8_1* xq,
                                        uint lane_q) {
    uint dm_bits = load_u32_a4(blk);
    float d    = f16_to_f32((ushort)(dm_bits & 0xFFFFu));
    float dmin = f16_to_f32((ushort)(dm_bits >> 16));

    uint s0 = load_u32_a4(blk + 4);
    uint s1 = load_u32_a4(blk + 8);
    uint s2 = load_u32_a4(blk + 12);

    uint c  = lane_q >> 1;      // 0..3
    uint hi = lane_q & 1u;      // 0 or 1 (offset 0 or 16 bytes inside chunk)

    uint sc0, m0, sc1, m1;
    decode_k4_scale_min(c << 1,       s0, s1, s2, &sc0, &m0);
    decode_k4_scale_min((c << 1) + 1, s0, s1, s2, &sc1, &m1);

    // SINGLE 128-bit coalesced load (global_load_b128)!!
    uint4 qv = *(__global const uint4*)(blk + 16 + (lane_q << 4));

    __global const block_q8_1* xb0 = xq + (c << 1);
    __global const block_q8_1* xb1 = xb0 + 1;

    // Load 4x int32 (= 16 signed int8 bytes) from each of the two Q8_1 blocks (L0/L1 hit!)
    int4 x0 = *(__global const int4*)(xb0->qs + (hi << 4));
    int4 x1 = *(__global const int4*)(xb1->qs + (hi << 4));

    int sum0 = 0;
    sum0 = dot4_ui(qv.x & 0x0F0F0F0Fu, x0.x, sum0);
    sum0 = dot4_ui(qv.y & 0x0F0F0F0Fu, x0.y, sum0);
    sum0 = dot4_ui(qv.z & 0x0F0F0F0Fu, x0.z, sum0);
    sum0 = dot4_ui(qv.w & 0x0F0F0F0Fu, x0.w, sum0);

    int sum1 = 0;
    sum1 = dot4_ui((qv.x >> 4) & 0x0F0F0F0Fu, x1.x, sum1);
    sum1 = dot4_ui((qv.y >> 4) & 0x0F0F0F0Fu, x1.y, sum1);
    sum1 = dot4_ui((qv.z >> 4) & 0x0F0F0F0Fu, x1.z, sum1);
    sum1 = dot4_ui((qv.w >> 4) & 0x0F0F0F0Fu, x1.w, sum1);

    float acc = d * ((float)sc0 * xb0->d * (float)sum0 + (float)sc1 * xb1->d * (float)sum1);
    if (hi == 0u) {
        acc -= dmin * ((float)m0 * xb0->s + (float)m1 * xb1->s);
    }
    return acc;
}

// Fast 128-bit Q4_K dot product with PRELOADED Q8_1 activation registers (for Fused Gate+Up / NR2!)
static inline float dot_q4k_preloaded(__global const uchar* blk,
                                      uint lane_q,
                                      int4 x0, int4 x1,
                                      float xd0, float xd1,
                                      float xs0, float xs1) {
    uint dm_bits = load_u32_a4(blk);
    float d    = f16_to_f32((ushort)(dm_bits & 0xFFFFu));
    float dmin = f16_to_f32((ushort)(dm_bits >> 16));
    uint s0 = load_u32_a4(blk + 4);
    uint s1 = load_u32_a4(blk + 8);
    uint s2 = load_u32_a4(blk + 12);

    uint c  = lane_q >> 1;
    uint hi = lane_q & 1u;
    uint sc0, m0, sc1, m1;
    decode_k4_scale_min(c << 1,       s0, s1, s2, &sc0, &m0);
    decode_k4_scale_min((c << 1) + 1, s0, s1, s2, &sc1, &m1);

    uint4 qv = *(__global const uint4*)(blk + 16 + (lane_q << 4));

    int sum0 = 0;
    sum0 = dot4_ui(qv.x & 0x0F0F0F0Fu, x0.x, sum0);
    sum0 = dot4_ui(qv.y & 0x0F0F0F0Fu, x0.y, sum0);
    sum0 = dot4_ui(qv.z & 0x0F0F0F0Fu, x0.z, sum0);
    sum0 = dot4_ui(qv.w & 0x0F0F0F0Fu, x0.w, sum0);

    int sum1 = 0;
    sum1 = dot4_ui((qv.x >> 4) & 0x0F0F0F0Fu, x1.x, sum1);
    sum1 = dot4_ui((qv.y >> 4) & 0x0F0F0F0Fu, x1.y, sum1);
    sum1 = dot4_ui((qv.z >> 4) & 0x0F0F0F0Fu, x1.z, sum1);
    sum1 = dot4_ui((qv.w >> 4) & 0x0F0F0F0Fu, x1.w, sum1);

    float acc = d * ((float)sc0 * xd0 * (float)sum0 + (float)sc1 * xd1 * (float)sum1);
    if (hi == 0u) {
        acc -= dmin * ((float)m0 * xs0 + (float)m1 * xs1);
    }
    return acc;
}

// Fast RDNA3 Q6_K dot product using hardware sudot4 (i8 * i8) + coalesced ushort/uint loads!
// 16 lanes per superblock (lane_sb = lane >> 4, k = lane & 15):
//   Wait: 32 lanes per superblock with ushort2/uint loads is even simpler & 100% coalesced!
//   Here: 16 lanes handle 16 weights each? Better: 16 lanes = 1 half (n=0..1), each lane reads 2 bytes -> 2x ushort?
//   Even cleaner: 32 lanes = 1 full superblock (2 halves, 2x 4 bytes/lane via ushort!) using dot4_ii!
//   Check alignment: 210B is 2B aligned -> ql[2*ii] is 2B aligned; pack 2 ushort pairs into 4B uint!
static inline uint load_u32_from_u16(__global const uchar* p) {
    uint lo = (uint)(*(__global const ushort*)p);
    uint hi = (uint)(*(__global const ushort*)(p + 2));
    return lo | (hi << 16);
}

// Packs 4x 6-bit unsigned values from ql4 (4 bytes) and qh4 (4 bytes) shifted by (ql_shift, qh_shift)
// minus 32 into 4 signed int8 bytes (exact range -32..31 fits cleanly in int8 without overflow!).
static inline int unpack_q6_4bytes(uint ql4, uint qh4, uint ql_shift, uint qh_shift) {
    uint lo = (ql4 >> ql_shift) & 0x0F0F0F0Fu;
    uint hi = ((qh4 >> qh_shift) & 0x03030303u) << 4;
    uint u6 = lo | hi;
    // Subtract 32 from each byte (safe: u6 bytes are 0..63 -> 0x40 - 0x20, borrow never crosses bytes if we add 0xE0 masked or use sub on high bit!)
    // Exact branchless per-byte subtract 32: flip bit 5? No: (u6 - 32) for 0..63 is equivalent to XOR with 0xE0 if shifted? Wait:
    //   0 -> -32 (0xE0), 31 -> -1 (0xFF), 32 -> 0 (0x00), 63 -> +31 (0x1F)
    //   OMG: for 6-bit unsigned u in 0..63: (int8)(u - 32) == (u ^ 0x20) sign-extended?! No:
    //     0 ^ 0x20 = 0x20 (32), wrong.
    //   Exact: u6 + 0xE0E0E0E0? No, carries! Do bit-clean: (u6 ^ 0x20202020u) -> 32..63 then 0..31.
    //   Better: split even/odd bytes or (u6 & 0x1F1F1F1Fu) - ((u6 & 0x20202020u)) ->
    //     if bit5=0:  b - 32 = (b | 0xE0) = b + 0xE0 (no carry into bit 8 because b < 32!)
    //     if bit5=1:  b - 32 = b & 0x1F!
    //   EXACT BRANCLESS: ((u6 & 0x1F1F1F1Fu) | (((~u6) & 0x20202020u) * 7u))!
    //     bit5=0 -> (~u6 & 0x20) = 0x20 -> 0x20 * 7 = 0xE0 -> b | 0xE0 = b - 32 (in int8)!
    //     bit5=1 -> (~u6 & 0x20) = 0x00 -> b & 0x1F = b - 32 (in int8)!
    //     ZERO carries, 3 ops total!!
    return (int)((u6 & 0x1F1F1F1Fu) | (((~u6) & 0x20202020u) * 7u));
}

// 16 lanes per Q6_K superblock -> 2 superblocks in parallel per wave32!!
// lane_k in 0..15:
//   n  = lane_k >> 3  (0 or 1: half of 128 weights)
//   ii = lane_k & 7   (0..7: 4-byte group inside 32-byte chunk -> exact 16-byte sub-block alignment!)
// Every lane handles 16 weights = 4x dot4_ii (v_dot4_i32_iu8) hardware instructions!
static inline float dot_q6k_q8_1_lane16(__global const uchar* blk,
                                        __global const block_q8_1* xq,
                                        uint lane_k) {
    float d = f16_to_f32(load_u16_a2(blk + 208));
    uint n  = lane_k >> 3;        // 0 or 1
    uint ii = lane_k & 7u;        // 0..7 (offset = ii * 4 bytes, 16-element group = ii >> 2!)
    uint is = ii >> 2;            // 0 if ii<4 (elems 0..15) else 1 (elems 16..31)

    __global const uchar* ql = blk + (n << 6) + (ii << 2);
    __global const uchar* qh = blk + 128 + (n << 5) + (ii << 2);
    __global const char*  sc = (__global const char*)(blk + 192 + (n << 3) + is);

    uint ql0 = load_u32_from_u16(ql);
    uint ql1 = load_u32_from_u16(ql + 32);
    uint qh0 = load_u32_from_u16(qh);

    int q1 = unpack_q6_4bytes(ql0, qh0, 0u, 0u);
    int q2 = unpack_q6_4bytes(ql1, qh0, 0u, 2u);
    int q3 = unpack_q6_4bytes(ql0, qh0, 4u, 4u);
    int q4 = unpack_q6_4bytes(ql1, qh0, 4u, 6u);

    __global const block_q8_1* b0 = xq + (n << 2);
    uint boff = ii << 2;
    int x1 = *(__global const int*)(b0[0].qs + boff);
    int x2 = *(__global const int*)(b0[1].qs + boff);
    int x3 = *(__global const int*)(b0[2].qs + boff);
    int x4 = *(__global const int*)(b0[3].qs + boff);

    int i1 = dot4_ii(q1, x1, 0);
    int i2 = dot4_ii(q2, x2, 0);
    int i3 = dot4_ii(q3, x3, 0);
    int i4 = dot4_ii(q4, x4, 0);

    float s = (float)(i1 * (int)sc[0]) * b0[0].d
            + (float)(i2 * (int)sc[2]) * b0[1].d
            + (float)(i3 * (int)sc[4]) * b0[2].d
            + (float)(i4 * (int)sc[6]) * b0[3].d;
    return d * s;
}

// =========================================================================
// 1. VECTORIZED ACTIVATION QUANTIZATION & FUSED RMSNORM + Q8_1
// =========================================================================

__kernel void quantize_q8_1(__global const float* __restrict x,
                            __global block_q8_1* __restrict y,
                            int n) {
    uint bid = wid_x() * 8u + (lid_x() >> 5);
    uint lane = lid_x() & 31u;
    uint idx = bid * 32u + lane;
    if (idx >= (uint)n) return;
    float v = x[idx];
    float amax = wave32_max(v >= 0.0f ? v : -v);
    float sum = wave32_sum(v);
    float d = amax * (1.0f / 127.0f);
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    y[bid].qs[lane] = q8_round(v * id);
    if (lane == 0u) {
        y[bid].d = d;
        y[bid].s = sum;
    }
}

__kernel void rmsnorm_f32(__global const float* __restrict x,
                          __global const float* __restrict w,
                          __global float* __restrict y,
                          int n, float eps) {
    __local float smem[8];
    uint tid = lid_x();
    int n4 = n >> 2;
    __global const float4* x4 = (__global const float4*)x;
    __global const float4* w4 = (__global const float4*)w;
    __global float4* y4 = (__global float4*)y;
    float ss = 0.0f;
    for (int i = (int)tid; i < n4; i += 256) {
        float4 v = x4[i];
        ss += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    }
    ss = wg256_sum(ss, smem);
    float inv = fast_rsqrt(ss / (float)n + eps);
    for (int i = (int)tid; i < n4; i += 256) {
        y4[i] = x4[i] * inv * w4[i];
    }
}

// Register-cached RMSNorm + Q8_1 (1 single global read of x & w, ZERO re-read!)
// Specialized fast path for n <= 4096 (8-16 floats/thread in registers, 8 waves * 32 lanes = 256 threads).
__kernel void rmsnorm_q8_1(__global const float* __restrict x,
                           __global const float* __restrict w,
                           __global block_q8_1* __restrict yq,
                           int n, float eps) {
    __local float smem[8];
    uint tid = lid_x();
    uint wave = tid >> 5;
    uint lane = tid & 31u;
    int n_blocks = n >> 5;

    float ss = 0.0f;
    if (n <= 4096) {
        // Each wave owns blocks [wave, wave+8, ...] — max 2 blocks/wave for n=4096 (16 floats/lane in regs!)
        float vr[2];
        int nb_per = (n_blocks + 7) >> 3;
        if (nb_per <= 2) {
            for (int k = 0; k < nb_per; k++) {
                int b = (int)wave + k * 8;
                float v = (b < n_blocks) ? x[(b << 5) + (int)lane] : 0.0f;
                vr[k] = v;
                ss += v * v;
            }
            ss = wg256_sum(ss, smem);
            float inv = fast_rsqrt(ss / (float)n + eps);
            for (int k = 0; k < nb_per; k++) {
                int b = (int)wave + k * 8;
                if (b < n_blocks) {
                    int idx = (b << 5) + (int)lane;
                    float v = vr[k] * inv * w[idx];
                    float amax = wave32_max(v >= 0.0f ? v : -v);
                    float sum = wave32_sum(v);
                    float d = amax * (1.0f / 127.0f);
                    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    yq[b].qs[lane] = q8_round(v * id);
                    if (lane == 0u) { yq[b].d = d; yq[b].s = sum; }
                }
            }
            return;
        }
    }
    int n4 = n >> 2;
    __global const float4* x4 = (__global const float4*)x;
    for (int i = (int)tid; i < n4; i += 256) {
        float4 v = x4[i];
        ss += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    }
    ss = wg256_sum(ss, smem);
    float inv = fast_rsqrt(ss / (float)n + eps);
    for (int b = (int)wave; b < n_blocks; b += 8) {
        int idx = (b << 5) + (int)lane;
        float v = x[idx] * inv * w[idx];
        float amax = wave32_max(v >= 0.0f ? v : -v);
        float sum = wave32_sum(v);
        float d = amax * (1.0f / 127.0f);
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        yq[b].qs[lane] = q8_round(v * id);
        if (lane == 0u) { yq[b].d = d; yq[b].s = sum; }
    }
}

// Register-cached Residual Add + RMSNorm + Q8_1 (ZERO re-read of x/res from global memory!)
__kernel void add_rmsnorm_q8_1(__global float* __restrict x,
                               __global const float* __restrict res,
                               __global const float* __restrict w,
                               __global block_q8_1* __restrict yq,
                               int n, float eps) {
    __local float smem[8];
    uint tid = lid_x();
    uint wave = tid >> 5;
    uint lane = tid & 31u;
    int n_blocks = n >> 5;

    float ss = 0.0f;
    if (n <= 4096) {
        float vr[2];
        int nb_per = (n_blocks + 7) >> 3;
        if (nb_per <= 2) {
            for (int k = 0; k < nb_per; k++) {
                int b = (int)wave + k * 8;
                float v = 0.0f;
                if (b < n_blocks) {
                    int idx = (b << 5) + (int)lane;
                    v = x[idx] + res[idx];
                    x[idx] = v;
                }
                vr[k] = v;
                ss += v * v;
            }
            ss = wg256_sum(ss, smem);
            float inv = fast_rsqrt(ss / (float)n + eps);
            for (int k = 0; k < nb_per; k++) {
                int b = (int)wave + k * 8;
                if (b < n_blocks) {
                    int idx = (b << 5) + (int)lane;
                    float v = vr[k] * inv * w[idx];
                    float amax = wave32_max(v >= 0.0f ? v : -v);
                    float sum = wave32_sum(v);
                    float d = amax * (1.0f / 127.0f);
                    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    yq[b].qs[lane] = q8_round(v * id);
                    if (lane == 0u) { yq[b].d = d; yq[b].s = sum; }
                }
            }
            return;
        }
    }
    int n4 = n >> 2;
    __global float4* x4 = (__global float4*)x;
    __global const float4* r4 = (__global const float4*)res;
    for (int i = (int)tid; i < n4; i += 256) {
        float4 v = x4[i] + r4[i];
        x4[i] = v;
        ss += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    }
    ss = wg256_sum(ss, smem);
    float inv = fast_rsqrt(ss / (float)n + eps);
    for (int b = (int)wave; b < n_blocks; b += 8) {
        int idx = (b << 5) + (int)lane;
        float v = x[idx] * inv * w[idx];
        float amax = wave32_max(v >= 0.0f ? v : -v);
        float sum = wave32_sum(v);
        float d = amax * (1.0f / 127.0f);
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        yq[b].qs[lane] = q8_round(v * id);
        if (lane == 0u) { yq[b].d = d; yq[b].s = sum; }
    }
}

__kernel void rmsnorm_batch(__global const float* __restrict x,
                            __global const float* __restrict w,
                            __global float* __restrict y,
                            int n, float eps) {
    __local float smem[8];
    uint m = wid_x();
    uint tid = lid_x();
    int n4 = n >> 2;
    __global const float4* x4 = (__global const float4*)(x + (size_t)m * n);
    __global const float4* w4 = (__global const float4*)w;
    __global float4* y4 = (__global float4*)(y + (size_t)m * n);
    float ss = 0.0f;
    for (int i = (int)tid; i < n4; i += 256) {
        float4 v = x4[i];
        ss += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    }
    ss = wg256_sum(ss, smem);
    float inv = fast_rsqrt(ss / (float)n + eps);
    for (int i = (int)tid; i < n4; i += 256) {
        y4[i] = x4[i] * inv * w4[i];
    }
}

// =========================================================================
// 2. ULTRA-FAST RDNA3 Q4_K & Q6_K GEMV (uint4 b128 + 4-SB MLP + sudot4!)
// =========================================================================

// Q4_K GEMV u4 (1 row/wave, 4 superblocks IN PARALLEL per wave, 128-bit b128 loads!)
// Launch: grid=((M + 7) / 8, 1, 1), block=(256, 1, 1) (8 waves = 8 rows/WG)
__kernel void gemv_q4k_u4_nr1(__global const uchar* __restrict W,
                              __global const block_q8_1* __restrict xq,
                              __global const float* __restrict bias,
                              __global float* __restrict y,
                              int M, int K, int has_bias) {
    uint wave = lid_x() >> 5;
    uint lane = lid_x() & 31u;
    int row = (int)(wid_x() * 8u + wave);
    if (row >= M) return;

    int n_sb = K >> 8;
    __global const uchar* r = W + (size_t)row * (size_t)n_sb * 144u;
    uint lane_sb = lane >> 3;   // 0..3 (4 superblocks processed in parallel!)
    uint lane_q  = lane & 7u;   // 0..7 (each reads 1 uint4 = 16B = 32 weights)

    float acc = 0.0f;
    for (int sb = (int)lane_sb; sb < n_sb; sb += 4) {
        acc += dot_q4k_q8_1_lane16(r + (size_t)sb * 144u, xq + (sb << 3), lane_q);
    }
    acc = wave32_sum(acc);
    if (lane == 0u) y[row] = has_bias ? (acc + bias[row]) : acc;
}

// Q4_K GEMV u4 NR=2 (2 rows/wave sharing xq registers + 4-SB MLP + b128 loads!)
// Launch: grid=((M + 15) / 16, 1, 1), block=(256, 1, 1) (8 waves * 2 rows = 16 rows/WG)
__kernel void gemv_q4k_u4_nr2(__global const uchar* __restrict W,
                              __global const block_q8_1* __restrict xq,
                              __global const float* __restrict bias,
                              __global float* __restrict y,
                              int M, int K, int has_bias) {
    uint wave = lid_x() >> 5;
    uint lane = lid_x() & 31u;
    int row0 = (int)(wid_x() * 16u + wave * 2u);
    if (row0 >= M) return;
    int do1 = (row0 + 1 < M);

    int n_sb = K >> 8;
    size_t rb = (size_t)n_sb * 144u;
    __global const uchar* r0 = W + (size_t)row0 * rb;
    __global const uchar* r1 = r0 + rb;
    uint lane_sb = lane >> 3;
    uint lane_q  = lane & 7u;
    uint c  = lane_q >> 1;
    uint hi = lane_q & 1u;

    float a0 = 0.0f, a1 = 0.0f;
    for (int sb = (int)lane_sb; sb < n_sb; sb += 4) {
        __global const block_q8_1* xb0 = xq + (sb << 3) + (c << 1);
        __global const block_q8_1* xb1 = xb0 + 1;
        int4 x0 = *(__global const int4*)(xb0->qs + (hi << 4));
        int4 x1 = *(__global const int4*)(xb1->qs + (hi << 4));
        float xd0 = xb0->d, xd1 = xb1->d, xs0 = xb0->s, xs1 = xb1->s;
        size_t off = (size_t)sb * 144u;
        a0 += dot_q4k_preloaded(r0 + off, lane_q, x0, x1, xd0, xd1, xs0, xs1);
        if (do1) a1 += dot_q4k_preloaded(r1 + off, lane_q, x0, x1, xd0, xd1, xs0, xs1);
    }
    a0 = wave32_sum(a0);
    if (do1) a1 = wave32_sum(a1);
    if (lane == 0u) {
        y[row0] = has_bias ? (a0 + bias[row0]) : a0;
        if (do1) y[row0 + 1] = has_bias ? (a1 + bias[row0 + 1]) : a1;
    }
}

// Q4_K GEMV u4 NR=4 (4 rows/wave sharing xq registers + 4-SB MLP + b128 loads!)
// Launch: grid=((M + 15) / 16, 1, 1), block=(128, 1, 1) (4 waves * 4 rows = 16 rows/WG)
__kernel void gemv_q4k_u4_nr4(__global const uchar* __restrict W,
                              __global const block_q8_1* __restrict xq,
                              __global const float* __restrict bias,
                              __global float* __restrict y,
                              int M, int K, int has_bias) {
    uint wave = lid_x() >> 5;
    uint lane = lid_x() & 31u;
    int row0 = (int)(wid_x() * 16u + wave * 4u);
    if (row0 >= M) return;

    int n_sb = K >> 8;
    size_t rb = (size_t)n_sb * 144u;
    __global const uchar* rp[4];
    for (int j = 0; j < 4; j++) rp[j] = W + (size_t)((row0 + j < M) ? (row0 + j) : row0) * rb;
    uint lane_sb = lane >> 3;
    uint lane_q  = lane & 7u;
    uint c  = lane_q >> 1;
    uint hi = lane_q & 1u;

    float a[4] = {0, 0, 0, 0};
    for (int sb = (int)lane_sb; sb < n_sb; sb += 4) {
        __global const block_q8_1* xb0 = xq + (sb << 3) + (c << 1);
        __global const block_q8_1* xb1 = xb0 + 1;
        int4 x0 = *(__global const int4*)(xb0->qs + (hi << 4));
        int4 x1 = *(__global const int4*)(xb1->qs + (hi << 4));
        float xd0 = xb0->d, xd1 = xb1->d, xs0 = xb0->s, xs1 = xb1->s;
        size_t off = (size_t)sb * 144u;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            a[j] += dot_q4k_preloaded(rp[j] + off, lane_q, x0, x1, xd0, xd1, xs0, xs1);
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        float s = wave32_sum(a[j]);
        if (lane == 0u && row0 + j < M) y[row0 + j] = has_bias ? (s + bias[row0 + j]) : s;
    }
}

// FUSED GATE + UP + SiLU(gate) * up with uint4 b128 + 4-SB MLP + sudot4!
// Launch: grid=((M + 7) / 8, 1, 1), block=(256, 1, 1) (8 waves = 8 rows/WG)
__kernel void fused_gate_up_silu_u4(__global const uchar* __restrict W_gate,
                                    __global const uchar* __restrict W_up,
                                    __global const block_q8_1* __restrict xq,
                                    __global float* __restrict y,
                                    int M, int K) {
    uint wave = lid_x() >> 5;
    uint lane = lid_x() & 31u;
    int row = (int)(wid_x() * 8u + wave);
    if (row >= M) return;

    int n_sb = K >> 8;
    size_t row_off = (size_t)row * (size_t)n_sb * 144u;
    __global const uchar* rg = W_gate + row_off;
    __global const uchar* ru = W_up   + row_off;
    uint lane_sb = lane >> 3;
    uint lane_q  = lane & 7u;
    uint c  = lane_q >> 1;
    uint hi = lane_q & 1u;

    float ag = 0.0f, au = 0.0f;
    for (int sb = (int)lane_sb; sb < n_sb; sb += 4) {
        __global const block_q8_1* xb0 = xq + (sb << 3) + (c << 1);
        __global const block_q8_1* xb1 = xb0 + 1;
        int4 x0 = *(__global const int4*)(xb0->qs + (hi << 4));
        int4 x1 = *(__global const int4*)(xb1->qs + (hi << 4));
        float xd0 = xb0->d, xd1 = xb1->d, xs0 = xb0->s, xs1 = xb1->s;
        size_t off = (size_t)sb * 144u;
        ag += dot_q4k_preloaded(rg + off, lane_q, x0, x1, xd0, xd1, xs0, xs1);
        au += dot_q4k_preloaded(ru + off, lane_q, x0, x1, xd0, xd1, xs0, xs1);
    }
    ag = wave32_sum(ag);
    au = wave32_sum(au);
    if (lane == 0u) y[row] = fast_silu(ag) * au;
}

// FUSED Q + K + V PROJECTION (Q4K Q, Q4K/Q6K K, Q6K/Q4K V) in ONE kernel launch!
// Reads xq once from cache, saturates ALL 96 CUs even for small kv_dim=256!
// Launch: grid=((q_dim + 2 * kv_dim + 7) / 8, 1, 1), block=(256, 1, 1)
__kernel void fused_qkv_u4(__global const uchar* __restrict Wq,
                           __global const float* __restrict Bq,
                           __global const uchar* __restrict Wk,
                           __global const float* __restrict Bk,
                           __global const uchar* __restrict Wv,
                           __global const float* __restrict Bv,
                           __global const block_q8_1* __restrict xq,
                           __global float* __restrict q_out,
                           __global float* __restrict k_out,
                           __global float* __restrict v_out,
                           int q_dim, int kv_dim, int K,
                           int wk_type, int wv_type, int has_bias) {
    uint wave = lid_x() >> 5;
    uint lane = lid_x() & 31u;
    int g_row = (int)(wid_x() * 8u + wave);
    int total = q_dim + 2 * kv_dim;
    if (g_row >= total) return;

    int n_sb = K >> 8;
    int ttype;
    __global const uchar* row_ptr;
    __global float* out_ptr;
    float bias = 0.0f;

    if (g_row < q_dim) {
        ttype = 12;
        row_ptr = Wq + (size_t)g_row * (size_t)n_sb * 144u;
        out_ptr = q_out + g_row;
        if (has_bias) bias = Bq[g_row];
    } else if (g_row < q_dim + kv_dim) {
        int r = g_row - q_dim;
        ttype = wk_type;
        size_t row_bytes = (ttype == 12) ? ((size_t)n_sb * 144u) : ((ttype == 14) ? ((size_t)n_sb * 210u) : ((size_t)(K >> 5) * 34u));
        row_ptr = Wk + (size_t)r * row_bytes;
        out_ptr = k_out + r;
        if (has_bias) bias = Bk[r];
    } else {
        int r = g_row - q_dim - kv_dim;
        ttype = wv_type;
        size_t row_bytes = (ttype == 12) ? ((size_t)n_sb * 144u) : ((ttype == 14) ? ((size_t)n_sb * 210u) : ((size_t)(K >> 5) * 34u));
        row_ptr = Wv + (size_t)r * row_bytes;
        out_ptr = v_out + r;
        if (has_bias) bias = Bv[r];
    }

    float acc = 0.0f;
    if (ttype == 12) {
        uint lane_sb = lane >> 3;
        uint lane_q  = lane & 7u;
        for (int sb = (int)lane_sb; sb < n_sb; sb += 4) {
            acc += dot_q4k_q8_1_lane16(row_ptr + (size_t)sb * 144u, xq + (sb << 3), lane_q);
        }
    } else if (ttype == 14) {
        uint lane_sb = lane >> 4;
        uint lane_k  = lane & 15u;
        for (int sb = (int)lane_sb; sb < n_sb; sb += 2) {
            acc += dot_q6k_q8_1_lane16(row_ptr + (size_t)sb * 210u, xq + (sb << 3), lane_k);
        }
    } else {
        int n_blk = K >> 5;
        uint lane_b = lane >> 3;
        uint lane_q = lane & 7u;
        for (int b = (int)lane_b; b < n_blk; b += 4) {
            __global const uchar* blk = row_ptr + (size_t)b * 34u;
            float dw = f16_to_f32(load_u16_a2(blk));
            int q4 = (int)load_u32_from_u16(blk + 2u + (lane_q << 2));
            __global const block_q8_1* xb = xq + b;
            int x4 = *(__global const int*)(xb->qs + (lane_q << 2));
            acc += dw * xb->d * (float)dot4_ii(q4, x4, 0);
        }
    }
    acc = wave32_sum(acc);
    if (lane == 0u) *out_ptr = acc + bias;
}

// Q6_K GEMV using hardware sudot4 (i8 * i8) + 2 superblocks/wave MLP!
// Launch: grid=((M + 7) / 8, 1, 1), block=(256, 1, 1) (8 waves = 8 rows/WG)
__kernel void gemv_q6k_sd4_nr1(__global const uchar* __restrict W,
                               __global const block_q8_1* __restrict xq,
                               __global const float* __restrict bias,
                               __global float* __restrict y,
                               int M, int K, int has_bias) {
    uint wave = lid_x() >> 5;
    uint lane = lid_x() & 31u;
    int row = (int)(wid_x() * 8u + wave);
    if (row >= M) return;

    int n_sb = K >> 8;
    __global const uchar* r = W + (size_t)row * (size_t)n_sb * 210u;
    uint lane_sb = lane >> 4;  // 0 or 1 (2 superblocks in parallel per wave!)
    uint lane_k  = lane & 15u; // 0..15

    float acc = 0.0f;
    for (int sb = (int)lane_sb; sb < n_sb; sb += 2) {
        acc += dot_q6k_q8_1_lane16(r + (size_t)sb * 210u, xq + (sb << 3), lane_k);
    }
    acc = wave32_sum(acc);
    if (lane == 0u) y[row] = has_bias ? (acc + bias[row]) : acc;
}

// Q6_K GEMV sudot4 NR=2 (2 rows/wave sharing xq reads — built for huge LM head 151936x2048!)
// Launch: grid=((M + 15) / 16, 1, 1), block=(256, 1, 1) (8 waves * 2 rows = 16 rows/WG)
__kernel void gemv_q6k_sd4_nr2(__global const uchar* __restrict W,
                               __global const block_q8_1* __restrict xq,
                               __global const float* __restrict bias,
                               __global float* __restrict y,
                               int M, int K, int has_bias) {
    uint wave = lid_x() >> 5;
    uint lane = lid_x() & 31u;
    int row0 = (int)(wid_x() * 16u + wave * 2u);
    if (row0 >= M) return;
    int do1 = (row0 + 1 < M);

    int n_sb = K >> 8;
    size_t rb = (size_t)n_sb * 210u;
    __global const uchar* r0 = W + (size_t)row0 * rb;
    __global const uchar* r1 = r0 + rb;
    uint lane_sb = lane >> 4;
    uint lane_k  = lane & 15u;
    uint n  = lane_k >> 3;
    uint ii = lane_k & 7u;
    uint is = ii >> 2;
    uint boff = ii << 2;

    float a0 = 0.0f, a1 = 0.0f;
    for (int sb = (int)lane_sb; sb < n_sb; sb += 2) {
        __global const block_q8_1* b0 = xq + (sb << 3) + (n << 2);
        int x1 = *(__global const int*)(b0[0].qs + boff);
        int x2 = *(__global const int*)(b0[1].qs + boff);
        int x3 = *(__global const int*)(b0[2].qs + boff);
        int x4 = *(__global const int*)(b0[3].qs + boff);
        float d1 = b0[0].d, d2 = b0[1].d, d3 = b0[2].d, d4 = b0[3].d;
        size_t off = (size_t)sb * 210u;

        // Row 0
        {
            __global const uchar* blk = r0 + off;
            float dw = f16_to_f32(load_u16_a2(blk + 208));
            __global const uchar* ql = blk + (n << 6) + boff;
            __global const uchar* qh = blk + 128 + (n << 5) + boff;
            __global const char*  sc = (__global const char*)(blk + 192 + (n << 3) + is);
            uint ql0 = load_u32_from_u16(ql);
            uint ql1 = load_u32_from_u16(ql + 32);
            uint qh0 = load_u32_from_u16(qh);
            a0 += dw * (
                (float)(dot4_ii(unpack_q6_4bytes(ql0, qh0, 0u, 0u), x1, 0) * (int)sc[0]) * d1 +
                (float)(dot4_ii(unpack_q6_4bytes(ql1, qh0, 0u, 2u), x2, 0) * (int)sc[2]) * d2 +
                (float)(dot4_ii(unpack_q6_4bytes(ql0, qh0, 4u, 4u), x3, 0) * (int)sc[4]) * d3 +
                (float)(dot4_ii(unpack_q6_4bytes(ql1, qh0, 4u, 6u), x4, 0) * (int)sc[6]) * d4
            );
        }
        if (do1) {
            __global const uchar* blk = r1 + off;
            float dw = f16_to_f32(load_u16_a2(blk + 208));
            __global const uchar* ql = blk + (n << 6) + boff;
            __global const uchar* qh = blk + 128 + (n << 5) + boff;
            __global const char*  sc = (__global const char*)(blk + 192 + (n << 3) + is);
            uint ql0 = load_u32_from_u16(ql);
            uint ql1 = load_u32_from_u16(ql + 32);
            uint qh0 = load_u32_from_u16(qh);
            a1 += dw * (
                (float)(dot4_ii(unpack_q6_4bytes(ql0, qh0, 0u, 0u), x1, 0) * (int)sc[0]) * d1 +
                (float)(dot4_ii(unpack_q6_4bytes(ql1, qh0, 0u, 2u), x2, 0) * (int)sc[2]) * d2 +
                (float)(dot4_ii(unpack_q6_4bytes(ql0, qh0, 4u, 4u), x3, 0) * (int)sc[4]) * d3 +
                (float)(dot4_ii(unpack_q6_4bytes(ql1, qh0, 4u, 6u), x4, 0) * (int)sc[6]) * d4
            );
        }
    }
    a0 = wave32_sum(a0);
    if (do1) a1 = wave32_sum(a1);
    if (lane == 0u) {
        y[row0] = has_bias ? (a0 + bias[row0]) : a0;
        if (do1) y[row0 + 1] = has_bias ? (a1 + bias[row0 + 1]) : a1;
    }
}

// Q6_K GEMV pure 128B/64B aligned-read NR=2 (for LM head comparison!)
// Also keep a fast split-WG Q4_K kernel specifically for tall-K small-M (ffn_down: 2048 x 11008!)
// Uses 2 waves per row (64 threads cooperate on 43 superblocks -> 2x more parallelism!).
// Launch: grid=((M + 3) / 4, 1, 1), block=(256, 1, 1) (4 rows/WG, 2 waves/row)
__kernel void gemv_q4k_u4_2wpr(__global const uchar* __restrict W,
                               __global const block_q8_1* __restrict xq,
                               __global const float* __restrict bias,
                               __global float* __restrict y,
                               int M, int K, int has_bias) {
    __local float smem[8];
    uint wave = lid_x() >> 5;   // 0..7
    uint lane = lid_x() & 31u;
    uint r_local = wave >> 1;   // 0..3
    uint r_half  = wave & 1u;   // 0 or 1
    int row = (int)(wid_x() * 4u + r_local);
    if (row >= M) return;

    int n_sb = K >> 8;
    __global const uchar* r = W + (size_t)row * (size_t)n_sb * 144u;
    uint sb_idx = r_half * 4u + (lane >> 3); // 0..7 -> 8 superblocks in parallel!
    uint lane_q = lane & 7u;

    float acc = 0.0f;
    for (int sb = (int)sb_idx; sb < n_sb; sb += 8) {
        acc += dot_q4k_q8_1_lane16(r + (size_t)sb * 144u, xq + (sb << 3), lane_q);
    }
    acc = wave32_sum(acc);
    if (lane == 0u) smem[wave] = acc;
    wg_sync();
    if (r_half == 0u && lane == 0u) {
        float tot = smem[r_local * 2u] + smem[r_local * 2u + 1u];
        y[row] = has_bias ? (tot + bias[row]) : tot;
    }
}

// =========================================================================
// 3. EMBEDDING, ROPE + KV STORE, FAST GQA FLASH-DECODE, ARGMAX (GRAPH-SAFE!)
// =========================================================================

__kernel void embed_q6k_dyn(__global const uchar* __restrict embd_w,
                            __global const int* __restrict d_tok,
                            __global float* __restrict out,
                            int embd) {
    uint i = wid_x() * 256u + lid_x();
    if (i >= (uint)embd) return;
    int tok = d_tok[0];
    int n_sb = embd >> 8;
    int sb = (int)(i >> 8);
    int r  = (int)(i & 255u);
    __global const uchar* blk = embd_w + ((size_t)tok * (size_t)n_sb + (size_t)sb) * 210u;
    float d = f16_to_f32(load_u16_a2(blk + 208));
    int n = r >> 7;
    int rem = r & 127;
    int qg = rem >> 5;
    int l  = rem & 31;
    int is = l >> 4;
    __global const uchar* ql = blk + n * 64;
    __global const uchar* qh = blk + 128 + n * 32;
    __global const char*  sc = (__global const char*)(blk + 192 + n * 8);
    int q;
    if (qg == 0)      q = (int)((ql[l]      & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
    else if (qg == 1) q = (int)((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
    else if (qg == 2) q = (int)((ql[l]      >> 4)   | (((qh[l] >> 4) & 3) << 4)) - 32;
    else              q = (int)((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3) << 4)) - 32;
    out[i] = d * (float)sc[is + qg * 2] * (float)q;
}

__kernel void rope_kv_store_f16_dyn(__global float* __restrict q,
                                    __global const float* __restrict k_in,
                                    __global const float* __restrict v_in,
                                    __global half* __restrict k_cache,
                                    __global half* __restrict v_cache,
                                    __global const float* __restrict rope_freqs,
                                    __global const int* __restrict d_pos,
                                    int n_head, int n_kv_head, int head_dim,
                                    int max_ctx, float freq_base, int rope_mode,
                                    int has_freqs) {
    int h = (int)wid_x();
    int i = (int)lid_x();
    int half_d = head_dim >> 1;
    if (i >= half_d || h >= n_head) return;

    int pos = d_pos[0];
    float freq = __builtin_exp2f(-((float)(2 * i) / (float)head_dim) * __builtin_log2f(freq_base));
    if (has_freqs) freq /= rope_freqs[i];
    float angle = (float)pos * freq;
    float cs = __builtin_cosf(angle);
    float sn = __builtin_sinf(angle);

    int i0 = (rope_mode == 0) ? i : (2 * i);
    int i1 = (rope_mode == 0) ? (i + half_d) : (2 * i + 1);

    __global float* qh = q + h * head_dim;
    float q0 = qh[i0], q1 = qh[i1];
    qh[i0] = q0 * cs - q1 * sn;
    qh[i1] = q0 * sn + q1 * cs;

    if (h < n_kv_head) {
        __global const float* kh = k_in + h * head_dim;
        __global const float* vh = v_in + h * head_dim;
        float k0 = kh[i0], k1 = kh[i1];
        size_t off = ((size_t)h * (size_t)max_ctx + kv_slot(pos, max_ctx)) * (size_t)head_dim;
        k_cache[off + i0] = (half)(k0 * cs - k1 * sn);
        k_cache[off + i1] = (half)(k0 * sn + k1 * cs);
        v_cache[off + i0] = (half)vh[i0];
        v_cache[off + i1] = (half)vh[i1];
    }
}

// Ultra-fast GQA Flash-Decode (v4):
//   - Supports head_dim=128 and head_dim=256, plus Sliding Window Attention (swa_window > 0)
//   - For head_dim==128 and win_len <= 2048: 2-pass LDS softmax (ZERO per-token exp2/rescale chain!)
//   - Otherwise: online-softmax Flash-Decode across all 8 waves!
// Launch: grid=(n_head, 1, 1), block=(256, 1, 1)
'''
# Compile a fixed four-elements-per-lane version for Muse's 128-wide heads.
# Keep the same reduction order as the generic path, including long contexts.
_ATTN_DECODE = r'''
__kernel void DECODE_NAME(__global const float* __restrict q,
                                      __global const half* __restrict k_cache,
                                      __global const half* __restrict v_cache,
                                      __global float* __restrict out,
                                      __global const int* __restrict d_pos,
                                      int n_head, int n_kv_head, int head_dim,
                                      int max_ctx, float scale, int swa_window) {
    __local float s_max[16];
    __local float s_sum[16];
    __local float s_out[8 * 256];
    __local float s_scores[2048];

    int h = (int)wid_x();
    int tid = (int)lid_x();
    int wave = tid >> 5;
    int lane = tid & 31;
    if (h >= n_head) return;

    int seq_len = d_pos[0] + 1;
    int t_start = (swa_window > 0 && seq_len > swa_window) ? (seq_len - swa_window) : 0;
    int win_len = seq_len - t_start;
    int kvh = h / (n_head / n_kv_head);

    float scale2 = scale * 1.44269504f;
    __global const float* qh = q + h * head_dim;
    __global const half* kc = k_cache + (size_t)kvh * (size_t)max_ctx * (size_t)head_dim;
    __global const half* vc = v_cache + (size_t)kvh * (size_t)max_ctx * (size_t)head_dim;

    // Fast 2-pass uint4 (128-bit, 8 halves/lane, 2 tokens/wave!) path for win_len <= 2048 && head_dim == 128
    if (win_len <= 2048 && head_dim == 128) {
        int sub = lane >> 4;          // 0 or 1 (2 tokens in parallel per wave!)
        int g   = lane & 15;          // 0..15 (each reads 1 uint4 = 8 halves = 16B)
        int sw  = wave * 2 + sub;     // 0..15 sub-waves
        int qbase = g << 3;
        float q0 = qh[qbase + 0] * scale2, q1 = qh[qbase + 1] * scale2;
        float q2 = qh[qbase + 2] * scale2, q3 = qh[qbase + 3] * scale2;
        float q4 = qh[qbase + 4] * scale2, q5 = qh[qbase + 5] * scale2;
        float q6 = qh[qbase + 6] * scale2, q7 = qh[qbase + 7] * scale2;

        float m_w = -1e30f;
        DECODE_UNROLL
        for (int t = t_start + sw; t < seq_len; t += 16) {
            uint4 ku = ((__global const uint4*)(kc + kv_slot(t, max_ctx) * 128u))[g];
            float dot = q0 * f16_to_f32((ushort)(ku.x & 0xFFFFu)) + q1 * f16_to_f32((ushort)(ku.x >> 16))
                      + q2 * f16_to_f32((ushort)(ku.y & 0xFFFFu)) + q3 * f16_to_f32((ushort)(ku.y >> 16))
                      + q4 * f16_to_f32((ushort)(ku.z & 0xFFFFu)) + q5 * f16_to_f32((ushort)(ku.z >> 16))
                      + q6 * f16_to_f32((ushort)(ku.w & 0xFFFFu)) + q7 * f16_to_f32((ushort)(ku.w >> 16));
            dot += as_float(__builtin_amdgcn_ds_bpermute((int)((lane ^ 8) << 2), as_int(dot)));
            dot += as_float(__builtin_amdgcn_ds_bpermute((int)((lane ^ 4) << 2), as_int(dot)));
            dot += as_float(__builtin_amdgcn_ds_bpermute((int)((lane ^ 2) << 2), as_int(dot)));
            dot += as_float(__builtin_amdgcn_ds_bpermute((int)((lane ^ 1) << 2), as_int(dot)));
            if (g == 0) {
                s_scores[t - t_start] = dot;
                if (dot > m_w) m_w = dot;
            }
        }
        if (g == 0) s_max[sw] = m_w;
        wg_sync();

        float gm = s_max[0];
        #pragma unroll
        for (int w = 1; w < 16; w++) if (s_max[w] > gm) gm = s_max[w];

        float l_w = 0.0f;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        DECODE_UNROLL
        for (int t = t_start + sw; t < seq_len; t += 16) {
            float wt = fast_exp2(s_scores[t - t_start] - gm);
            l_w += wt;
            uint4 vu = ((__global const uint4*)(vc + kv_slot(t, max_ctx) * 128u))[g];
            a0 += wt * f16_to_f32((ushort)(vu.x & 0xFFFFu));
            a1 += wt * f16_to_f32((ushort)(vu.x >> 16));
            a2 += wt * f16_to_f32((ushort)(vu.y & 0xFFFFu));
            a3 += wt * f16_to_f32((ushort)(vu.y >> 16));
            a4 += wt * f16_to_f32((ushort)(vu.z & 0xFFFFu));
            a5 += wt * f16_to_f32((ushort)(vu.z >> 16));
            a6 += wt * f16_to_f32((ushort)(vu.w & 0xFFFFu));
            a7 += wt * f16_to_f32((ushort)(vu.w >> 16));
        }
        if (g == 0) s_sum[sw] = l_w;
        __local float* so = s_out + sw * 128 + qbase;
        so[0] = a0; so[1] = a1; so[2] = a2; so[3] = a3;
        so[4] = a4; so[5] = a5; so[6] = a6; so[7] = a7;
        wg_sync();

        if (wave == 0) {
            float gl = 0.0f;
            #pragma unroll
            for (int w = 0; w < 16; w++) gl += s_sum[w];
            float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
            float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
            int idx = lane * 4;
            #pragma unroll
            for (int w = 0; w < 16; w++) {
                r0 += s_out[w * 128 + idx + 0];
                r1 += s_out[w * 128 + idx + 1];
                r2 += s_out[w * 128 + idx + 2];
                r3 += s_out[w * 128 + idx + 3];
            }
            ((__global float4*)(out + h * 128))[lane] = (float4)(r0 * inv_l, r1 * inv_l, r2 * inv_l, r3 * inv_l);
        }
        return;
    }

    // Online-softmax Flash-Decode (long context > 2048 OR head_dim == 256!)
    int elems = DECODE_ELEMS;
    float qv[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int e = 0; e < elems; e++) qv[e] = qh[lane + e * 32] * scale2;

    float m_i = -1e30f;
    float l_i = 0.0f;
    DECODE_UNROLL
    for (int t = t_start + wave; t < seq_len; t += 8) {
        size_t toff = kv_slot(t, max_ctx) * (size_t)head_dim;
        float dot = 0.0f;
        for (int e = 0; e < elems; e++) dot += qv[e] * (float)kc[toff + lane + e * 32];
        dot = wave32_sum(dot);
        float m_new = dot > m_i ? dot : m_i;
        float alpha = fast_exp2(m_i - m_new);
        float beta  = fast_exp2(dot - m_new);
        l_i = l_i * alpha + beta;
        for (int e = 0; e < elems; e++) acc[e] = acc[e] * alpha + beta * (float)vc[toff + lane + e * 32];
        m_i = m_new;
    }

    if (lane == 0) { s_max[wave] = m_i; s_sum[wave] = l_i; }
    for (int e = 0; e < elems; e++) s_out[wave * 256 + lane + e * 32] = acc[e];
    wg_sync();

    if (wave == 0) {
        float gm = -1e30f;
        for (int w = 0; w < 8; w++) if (s_sum[w] > 0.0f && s_max[w] > gm) gm = s_max[w];
        float gl = 0.0f;
        float ws[8];
        for (int w = 0; w < 8; w++) {
            ws[w] = (s_sum[w] > 0.0f) ? fast_exp2(s_max[w] - gm) : 0.0f;
            gl += s_sum[w] * ws[w];
        }
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        __global float* oh = out + h * head_dim;
        for (int e = 0; e < elems; e++) {
            int idx = lane + e * 32;
            float val = 0.0f;
            for (int w = 0; w < 8; w++) val += s_out[w * 256 + idx] * ws[w];
            oh[idx] = val * inv_l;
        }
    }
}

'''
for _name, _elems, _unroll in (
    ('gqa_attn_decode_f16_dyn', 'head_dim >> 5', ''),
    ('gqa_attn_decode_128_f16_dyn', '4', '#pragma unroll 2'),
):
    KERNEL_SOURCE += (_ATTN_DECODE.replace('DECODE_NAME', _name)
                      .replace('DECODE_ELEMS', _elems).replace('DECODE_UNROLL', _unroll))
KERNEL_SOURCE += r'''
// Muse, 128 dimensions. Score tiles distribute each head over more WGPs.
// Keep the reference dot-product order, including the two different
// reductions used for sliding attention and global attention beyond 2048.
__kernel void muse_scores(__global const float *q, __global const half *keys,
        __global float *scores, __global float *maxima, __global const int *position,
        int heads_per_kv, int capacity, float scale, int window, int pitch) {
    int h = wid_x(), tile = wid_y(), tid = lid_x();
    int n = position[0] + 1;
    int start = window && n > window ? n - window : 0;
    n -= start;
    int first = tile * 128;
    if (first >= n) return;
    int end = first + 128 < n ? first + 128 : n;
    int lane = tid & 31, wave = tid >> 5;
    q += h * 128;
    keys += (size_t)(h / heads_per_kv) * capacity * 128;
    scores += h * pitch;
    float s = scale * 1.44269504f;
    if (n > 2048) {
        float x[8] = {0};
        for(int e=0;e<4;e++) x[e]=q[lane+e*32]*s;
        #pragma unroll 2
        for (int t=first+wave; t<end; t+=8) {
            __global const half *k = keys + t * 128 + lane;
            float v=0;
            for(int e=0;e<4;e++) v+=x[e]*(float)k[e*32];
            v = wave32_sum(v);
            if (!lane) scores[t] = v;
        }
        return;
    }
    int g = lane & 15;
    int sw = tid >> 4;
    float x[8];
    #pragma unroll
    for(int i=0;i<8;i++) x[i] = q[g*8+i]*s;
    float m = -1e30f;
    #pragma unroll 2
    for(int t=first+sw;t<end;t+=16) {
        uint4 ku = ((__global const uint4*)(keys + kv_slot(start+t,capacity)*128u))[g];
        float dot = x[0]*f16_to_f32((ushort)ku.x) + x[1]*f16_to_f32((ushort)(ku.x>>16))
                  + x[2]*f16_to_f32((ushort)ku.y) + x[3]*f16_to_f32((ushort)(ku.y>>16))
                  + x[4]*f16_to_f32((ushort)ku.z) + x[5]*f16_to_f32((ushort)(ku.z>>16))
                  + x[6]*f16_to_f32((ushort)ku.w) + x[7]*f16_to_f32((ushort)(ku.w>>16));
        #pragma unroll
        for (int i=8;i;i>>=1) dot += as_float(__builtin_amdgcn_ds_bpermute((lane^i)<<2,as_int(dot)));
        if (!g) { scores[t]=dot; m = dot>m ? dot : m; }
    }
    __local float peak[16];
    if (!g) peak[sw] = m;
    wg_sync();
    if (!wave) {
        float v = wave32_max(lane<16 ? peak[lane] : -1e30f);
        if (!lane) maxima[h*16+tile] = v;
    }
}

// Preserve the reference accumulation order over 16 local or 8 global streams.
__kernel void muse_values(__global const float *scores, __global const float *maxima,
        __global const half *values, __global float *out, __global const int *position,
        int heads_per_kv, int capacity, int window, int pitch) {
    int h = wid_x(), tid = lid_x();
    int n = position[0]+1;
    int start = window && n > window ? n-window : 0;
    n -= start;
    scores += h*pitch;
    values += (size_t)(h/heads_per_kv)*capacity*128;

    out += h*128;
    __local float lds[16*128];
    __local float sums[16], peaks[8];
    if (n<=2048) {
        int sw = tid >> 4, g = tid & 15;
        float gm = -1e30f;
        #pragma unroll
        for(int i=0;i<16;i++) {
            float mx = i*128<n ? maxima[h*16+i] : -1e30f;
            gm = gm>mx ? gm : mx;
        }
        float a[8] = {0};
        float l=0;
        #pragma unroll 12
        for (int t=sw;t<n;t+=16) {
            float w = fast_exp2(scores[t]-gm);
            l += w;
            __global const half *v = values + kv_slot(start+t,capacity)*128 + g*(8);
            #pragma unroll
            for (int j=0;j<8;j++) a[j]+=w*(float)v[j];
        }
        if(!g) sums[sw]=l;
        for (int j=0;j<8;j++) lds[tid*(8)+j]=a[j];
        wg_sync();
        if (tid<128) {
            float den=0, num=0;
            #pragma unroll
            for(int i=0;i<16;i++) { den+=sums[i]; num+=lds[i*128+tid]; }
            out[tid]=num*(den>0 ? 1.0f/den : 0.0f);
        }
        return;
    }
    int sw=tid>>5, g=tid&31;
    float a[4] = {0};
    float m = -1e30f, l=0;
    #pragma unroll 12
    for(int t=sw;t<n;t+=8) {
        float dot=scores[t];
        float nm = dot>m ? dot:m;
        float alpha=fast_exp2(m-nm), beta=fast_exp2(dot-nm);
        l=l*alpha+beta;
        #pragma unroll
        for(int j=0;j<4;j++) a[j]=a[j]*alpha+beta*(float)values[t*128+g+j*32];
        m=nm;
    }
    if(!g){peaks[sw]=m;sums[sw]=l;}
    for(int j=0;j<4;j++) lds[sw*128+g+j*32]=a[j];
    wg_sync();
    if(tid<128) {
        float gm=-1e30f,l=0,a=0,ws[8];
        for(int i=0;i<8;i++) if(sums[i]>0 && peaks[i]>gm) gm=peaks[i];
        for(int i=0;i<8;i++) {
            ws[i]=sums[i]>0?fast_exp2(peaks[i]-gm):0.0f;
            l+=sums[i]*ws[i];
        }
        float inv_l=l>0?1.0f/l:0.0f;
        for(int i=0;i<8;i++) a+=lds[i*128+tid]*ws[i];
        out[tid]=a*inv_l;
    }
}


// Compact a superset of the sampler's existing temperature candidates.
// Host code restores vocabulary order and reapplies the original double
// precision threshold. Count overflow triggers full sampling on the host.
__kernel void temperature_candidates(__global const float* logits,
                                      __global const int* best,
                                      __global int* out, int n, float margin, int cap) {
    int i = (int)(wid_x() * 256u + lid_x());
    if (i >= n) return;
    float v = logits[i];
    if (v >= logits[best[0]] - margin) {
        int slot = __atomic_fetch_add(out, 1, __ATOMIC_RELAXED);
        if (slot < cap) {
            out[1 + 2*slot] = i;
            out[2 + 2*slot] = as_int(v);
        }
    }
}

__kernel void argmax_f32(__global const float* __restrict logits,
                         __global int* __restrict out_tok,
                         int n) {
    __local float s_val[8];
    __local int   s_idx[8];
    uint tid = lid_x();
    uint wave = tid >> 5;
    uint lane = tid & 31u;

    float best_v = -1e30f;
    int   best_i = 0;
    int n4 = n >> 2;
    __global const float4* l4 = (__global const float4*)logits;
    for (int i = (int)tid; i < n4; i += 256) {
        float4 v = l4[i];
        int base = i << 2;
        if (v.x > best_v) { best_v = v.x; best_i = base; }
        if (v.y > best_v) { best_v = v.y; best_i = base + 1; }
        if (v.z > best_v) { best_v = v.z; best_i = base + 2; }
        if (v.w > best_v) { best_v = v.w; best_i = base + 3; }
    }
    for (int i = (n4 << 2) + (int)tid; i < n; i += 256) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    for (uint off = 16u; off > 0u; off >>= 1) {
        uint src = (lane ^ off) << 2;
        float ov = as_float(__builtin_amdgcn_ds_bpermute((int)src, as_int(best_v)));
        int   oi = __builtin_amdgcn_ds_bpermute((int)src, best_i);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0u) { s_val[wave] = best_v; s_idx[wave] = best_i; }
    wg_sync();
    if (wave == 0u) {
        float bv = (lane < 8u) ? s_val[lane] : -1e30f;
        int   bi = (lane < 8u) ? s_idx[lane] : 0;
        for (uint off = 4u; off > 0u; off >>= 1) {
            uint src = (lane ^ off) << 2;
            float ov = as_float(__builtin_amdgcn_ds_bpermute((int)src, as_int(bv)));
            int   oi = __builtin_amdgcn_ds_bpermute((int)src, bi);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) out_tok[0] = bi;
    }
}

// =========================================================================
// 4. FAST BATCHED PREFILL (M > 1: uint4 b128 + sudot4!)
// =========================================================================

__kernel void embed_q6k_batch(__global const uchar* __restrict embd_w,
                              __global const int* __restrict toks,
                              __global float* __restrict out,
                              int embd, int M) {
    uint i = wid_x() * 256u + lid_x();
    uint m = wid_y();
    if (i >= (uint)embd || m >= (uint)M) return;
    int tok = toks[m];
    int n_sb = embd >> 8;
    int sb = (int)(i >> 8);
    int r  = (int)(i & 255u);
    __global const uchar* blk = embd_w + ((size_t)tok * (size_t)n_sb + (size_t)sb) * 210u;
    float d = f16_to_f32(load_u16_a2(blk + 208));
    int n = r >> 7;
    int rem = r & 127;
    int qg = rem >> 5;
    int l  = rem & 31;
    int is = l >> 4;
    __global const uchar* ql = blk + n * 64;
    __global const uchar* qh = blk + 128 + n * 32;
    __global const char*  sc = (__global const char*)(blk + 192 + n * 8);
    int q;
    if (qg == 0)      q = (int)((ql[l]      & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
    else if (qg == 1) q = (int)((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
    else if (qg == 2) q = (int)((ql[l]      >> 4)   | (((qh[l] >> 4) & 3) << 4)) - 32;
    else              q = (int)((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3) << 4)) - 32;
    out[(size_t)m * (size_t)embd + i] = d * (float)sc[is + qg * 2] * (float)q;
}

__kernel void gemm_q4k_q8_1_b8(__global const uchar* __restrict W,
                               __global const block_q8_1* __restrict XQ,
                               __global const float* __restrict bias,
                               __global float* __restrict Y,
                               int N, int K, int M, int has_bias, int add_to_y) {
    uint wave = lid_x() >> 5;
    uint lane = lid_x() & 31u;
    int row = (int)(wid_x() * 8u + wave);
    int m0  = (int)(wid_y() * 8u);
    if (row >= N) return;

    int n_sb = K >> 8;
    int xq_stride = K >> 5;
    __global const uchar* rw = W + (size_t)row * (size_t)n_sb * 144u;
    uint lane_sb = lane >> 3;
    uint lane_q  = lane & 7u;
    uint c  = lane_q >> 1;
    uint hi = lane_q & 1u;
    int nm = M - m0;
    if (nm > 8) nm = 8;

    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int sb = (int)lane_sb; sb < n_sb; sb += 4) {
        __global const uchar* blk = rw + (size_t)sb * 144u;
        uint dm_bits = load_u32_a4(blk);
        float d  = f16_to_f32((ushort)(dm_bits & 0xFFFFu));
        float dm = f16_to_f32((ushort)(dm_bits >> 16));
        uint s0 = load_u32_a4(blk + 4);
        uint s1 = load_u32_a4(blk + 8);
        uint s2 = load_u32_a4(blk + 12);
        uint sc0, mm0, sc1, mm1;
        decode_k4_scale_min(c << 1,       s0, s1, s2, &sc0, &mm0);
        decode_k4_scale_min((c << 1) + 1, s0, s1, s2, &sc1, &mm1);
        float ds0 = d * (float)sc0, ds1 = d * (float)sc1;
        float dm0 = dm * (float)mm0, dm1 = dm * (float)mm1;

        uint4 qv = *(__global const uint4*)(blk + 16 + (lane_q << 4));
        uint qlx = qv.x & 0x0F0F0F0Fu, qly = qv.y & 0x0F0F0F0Fu, qlz = qv.z & 0x0F0F0F0Fu, qlw = qv.w & 0x0F0F0F0Fu;
        uint qhx = (qv.x >> 4) & 0x0F0F0F0Fu, qhy = (qv.y >> 4) & 0x0F0F0F0Fu, qhz = (qv.z >> 4) & 0x0F0F0F0Fu, qhw = (qv.w >> 4) & 0x0F0F0F0Fu;

        for (int t = 0; t < nm; t++) {
            __global const block_q8_1* xb0 = XQ + (size_t)(m0 + t) * (size_t)xq_stride + (sb << 3) + (c << 1);
            __global const block_q8_1* xb1 = xb0 + 1;
            int4 x0 = *(__global const int4*)(xb0->qs + (hi << 4));
            int4 x1 = *(__global const int4*)(xb1->qs + (hi << 4));
            int sum0 = dot4_ui(qlw, x0.w, dot4_ui(qlz, x0.z, dot4_ui(qly, x0.y, dot4_ui(qlx, x0.x, 0))));
            int sum1 = dot4_ui(qhw, x1.w, dot4_ui(qhz, x1.z, dot4_ui(qhy, x1.y, dot4_ui(qhx, x1.x, 0))));
            acc[t] += ds0 * xb0->d * (float)sum0 + ds1 * xb1->d * (float)sum1;
            if (hi == 0u) acc[t] -= dm0 * xb0->s + dm1 * xb1->s;
        }
    }

    for (int t = 0; t < nm; t++) {
        float s = wave32_sum(acc[t]);
        if (lane == 0u) {
            size_t oi = (size_t)(m0 + t) * (size_t)N + (size_t)row;
            if (has_bias) s += bias[row];
            Y[oi] = add_to_y ? (Y[oi] + s) : s;
        }
    }
}

__kernel void gemm_q6k_q8_1_b8(__global const uchar* __restrict W,
                               __global const block_q8_1* __restrict XQ,
                               __global const float* __restrict bias,
                               __global float* __restrict Y,
                               int N, int K, int M, int has_bias, int add_to_y) {
    uint wave = lid_x() >> 5;
    uint lane = lid_x() & 31u;
    int row = (int)(wid_x() * 8u + wave);
    int m0  = (int)(wid_y() * 8u);
    if (row >= N) return;

    int n_sb = K >> 8;
    int xq_stride = K >> 5;
    __global const uchar* rw = W + (size_t)row * (size_t)n_sb * 210u;
    uint lane_sb = lane >> 4;
    uint lane_k  = lane & 15u;
    uint n  = lane_k >> 3;
    uint ii = lane_k & 7u;
    uint is = ii >> 2;
    uint boff = ii << 2;
    int nm = M - m0;
    if (nm > 8) nm = 8;

    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int sb = (int)lane_sb; sb < n_sb; sb += 2) {
        __global const uchar* blk = rw + (size_t)sb * 210u;
        float dw = f16_to_f32(load_u16_a2(blk + 208));
        __global const uchar* ql = blk + (n << 6) + boff;
        __global const uchar* qh = blk + 128 + (n << 5) + boff;
        __global const char*  sc = (__global const char*)(blk + 192 + (n << 3) + is);
        uint ql0 = load_u32_from_u16(ql);
        uint ql1 = load_u32_from_u16(ql + 32);
        uint qh0 = load_u32_from_u16(qh);
        int q1 = unpack_q6_4bytes(ql0, qh0, 0u, 0u);
        int q2 = unpack_q6_4bytes(ql1, qh0, 0u, 2u);
        int q3 = unpack_q6_4bytes(ql0, qh0, 4u, 4u);
        int q4 = unpack_q6_4bytes(ql1, qh0, 4u, 6u);
        float s0 = dw * (float)sc[0];
        float s2 = dw * (float)sc[2];
        float s4 = dw * (float)sc[4];
        float s6 = dw * (float)sc[6];

        for (int t = 0; t < nm; t++) {
            __global const block_q8_1* b0 = XQ + (size_t)(m0 + t) * (size_t)xq_stride + (sb << 3) + (n << 2);
            int x1 = *(__global const int*)(b0[0].qs + boff);
            int x2 = *(__global const int*)(b0[1].qs + boff);
            int x3 = *(__global const int*)(b0[2].qs + boff);
            int x4 = *(__global const int*)(b0[3].qs + boff);
            acc[t] += s0 * b0[0].d * (float)dot4_ii(q1, x1, 0)
                    + s2 * b0[1].d * (float)dot4_ii(q2, x2, 0)
                    + s4 * b0[2].d * (float)dot4_ii(q3, x3, 0)
                    + s6 * b0[3].d * (float)dot4_ii(q4, x4, 0);
        }
    }

    for (int t = 0; t < nm; t++) {
        float s = wave32_sum(acc[t]);
        if (lane == 0u) {
            size_t oi = (size_t)(m0 + t) * (size_t)N + (size_t)row;
            if (has_bias) s += bias[row];
            Y[oi] = add_to_y ? (Y[oi] + s) : s;
        }
    }
}

__kernel void quantize_q8_1_batch(__global const float* __restrict x,
                                  __global block_q8_1* __restrict y,
                                  int K) {
    uint m = wid_y();
    uint b = wid_x() * 8u + (lid_x() >> 5);
    uint lane = lid_x() & 31u;
    uint xq_stride = (uint)(K >> 5);
    if (b >= xq_stride) return;
    float v = x[(size_t)m * (size_t)K + b * 32u + lane];
    float amax = wave32_max(v >= 0.0f ? v : -v);
    float sum = wave32_sum(v);
    float d = amax * (1.0f / 127.0f);
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    __global block_q8_1* blk = y + (size_t)m * (size_t)xq_stride + b;
    blk->qs[lane] = q8_round(v * id);
    if (lane == 0u) { blk->d = d; blk->s = sum; }
}

__kernel void rope_kv_store_f16_batch(__global float* __restrict q,
                                      __global const float* __restrict k_in,
                                      __global const float* __restrict v_in,
                                      __global half* __restrict k_cache,
                                      __global half* __restrict v_cache,
                                      __global const float* __restrict rope_freqs,
                                      int start_pos, int n_head, int n_kv_head,
                                      int head_dim, int max_ctx, float freq_base,
                                      int rope_mode, int has_freqs) {
    int h = (int)wid_x();
    int m = (int)wid_y();
    int i = (int)lid_x();
    int half_d = head_dim >> 1;
    if (i >= half_d || h >= n_head) return;

    int pos = start_pos + m;
    float freq = __builtin_exp2f(-((float)(2 * i) / (float)head_dim) * __builtin_log2f(freq_base));
    if (has_freqs) freq /= rope_freqs[i];
    float angle = (float)pos * freq;
    float cs = __builtin_cosf(angle);
    float sn = __builtin_sinf(angle);
    int i0 = (rope_mode == 0) ? i : (2 * i);
    int i1 = (rope_mode == 0) ? (i + half_d) : (2 * i + 1);

    int q_dim = n_head * head_dim;
    __global float* qh = q + (size_t)m * q_dim + h * head_dim;
    float q0 = qh[i0], q1 = qh[i1];
    qh[i0] = q0 * cs - q1 * sn;
    qh[i1] = q0 * sn + q1 * cs;

    if (h < n_kv_head) {
        int kv_dim = n_kv_head * head_dim;
        __global const float* kh = k_in + (size_t)m * kv_dim + h * head_dim;
        __global const float* vh = v_in + (size_t)m * kv_dim + h * head_dim;
        float k0 = kh[i0], k1 = kh[i1];
        size_t off = ((size_t)h * (size_t)max_ctx + kv_slot(pos, max_ctx)) * (size_t)head_dim;
        k_cache[off + i0] = (half)(k0 * cs - k1 * sn);
        k_cache[off + i1] = (half)(k0 * sn + k1 * cs);
        v_cache[off + i0] = (half)vh[i0];
        v_cache[off + i1] = (half)vh[i1];
    }
}

__kernel void gqa_attn_prefill_f16(__global const float* __restrict q,
                                   __global const half* __restrict k_cache,
                                   __global const half* __restrict v_cache,
                                   __global float* __restrict out,
                                   int start_pos, int n_head, int n_kv_head,
                                   int head_dim, int max_ctx, float scale,
                                   int swa_window) {
    __local float s_max[8];
    __local float s_sum[8];
    __local float s_out[8 * 256];

    int h = (int)wid_x();
    int m = (int)wid_y();
    int tid = (int)lid_x();
    int wave = tid >> 5;
    int lane = tid & 31;
    if (h >= n_head) return;

    int seq_len = start_pos + m + 1;
    int t_start = (swa_window > 0 && seq_len > swa_window) ? (seq_len - swa_window) : 0;
    int kvh = h / (n_head / n_kv_head);
    int q_dim = n_head * head_dim;
    float scale2 = scale * 1.44269504f;
    __global const float* qh = q + (size_t)m * q_dim + h * head_dim;
    __global const half* kc = k_cache + (size_t)kvh * (size_t)max_ctx * (size_t)head_dim;
    __global const half* vc = v_cache + (size_t)kvh * (size_t)max_ctx * (size_t)head_dim;

    int elems = head_dim >> 5;
    float qv[8] = {0,0,0,0,0,0,0,0};
    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int e = 0; e < elems; e++) qv[e] = qh[lane + e * 32] * scale2;

    float m_i = -1e30f;
    float l_i = 0.0f;
    for (int t = t_start + wave; t < seq_len; t += 8) {
        size_t toff = kv_slot(t, max_ctx) * (size_t)head_dim;
        float dot = 0.0f;
        for (int e = 0; e < elems; e++) dot += qv[e] * (float)kc[toff + lane + e * 32];
        dot = wave32_sum(dot);
        float m_new = dot > m_i ? dot : m_i;
        float alpha = fast_exp2(m_i - m_new);
        float beta  = fast_exp2(dot - m_new);
        l_i = l_i * alpha + beta;
        for (int e = 0; e < elems; e++) acc[e] = acc[e] * alpha + beta * (float)vc[toff + lane + e * 32];
        m_i = m_new;
    }

    if (lane == 0) { s_max[wave] = m_i; s_sum[wave] = l_i; }
    for (int e = 0; e < elems; e++) s_out[wave * 256 + lane + e * 32] = acc[e];
    wg_sync();

    if (wave == 0) {
        float gm = -1e30f;
        for (int w = 0; w < 8; w++) if (s_sum[w] > 0.0f && s_max[w] > gm) gm = s_max[w];
        float gl = 0.0f;
        float ws[8];
        for (int w = 0; w < 8; w++) { ws[w] = s_sum[w] > 0.0f ? fast_exp2(s_max[w] - gm) : 0.0f; gl += s_sum[w] * ws[w]; }
        float inv_l = gl > 0.0f ? (1.0f / gl) : 0.0f;
        __global float* oh = out + (size_t)m * q_dim + h * head_dim;
        for (int e = 0; e < elems; e++) {
            int idx = lane + e * 32;
            float val = 0.0f;
            for (int w = 0; w < 8; w++) val += s_out[w * 256 + idx] * ws[w];
            oh[idx] = val * inv_l;
        }
    }
}

__kernel void silu_mul_f32(__global float* __restrict g,
                           __global const float* __restrict u,
                           int n) {
    uint i = wid_x() * 256u + lid_x();
    if (i < (uint)n) g[i] = fast_silu(g[i]) * u[i];
}

__kernel void vec_add_f32(__global float* __restrict x,
                          __global const float* __restrict r,
                          int n) {
    uint i = wid_x() * 256u + lid_x();
    if (i < (uint)n) x[i] += r[i];
}

__kernel void bw_read_u4(__global const uint4* __restrict src,
                         __global float* __restrict sink,
                         int n4) {
    uint tid = wid_x() * 256u + lid_x();
    uint acc = 0u;
    for (uint i = tid; i < (uint)n4; i += 65536u) {
        uint4 v = src[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xDEADBEEFu) sink[tid] = (float)acc;
}

// =========================================================================
// 5. MAGMA v4 — Q8_0 (34B/32) + Q4_K EMBEDDINGS
// =========================================================================

// Q8_0 GEMV sudot4 NR=1 (4 blocks/wave MLP, 2B-aligned u16->u32 loads!)
// Launch: grid=((M + 7) / 8, 1, 1), block=(256, 1, 1)
__kernel void gemv_q8_0_sd4_nr1(__global const uchar* __restrict W,
                                __global const block_q8_1* __restrict xq,
                                __global const float* __restrict bias,
                                __global float* __restrict y,
                                int M, int K, int has_bias) {
    uint wave = lid_x() >> 5;
    uint lane = lid_x() & 31u;
    int row = (int)(wid_x() * 8u + wave);
    if (row >= M) return;

    int n_blk = K >> 5;
    __global const uchar* r = W + (size_t)row * (size_t)n_blk * 34u;
    uint lane_b = lane >> 3;
    uint lane_q = lane & 7u;

    float acc = 0.0f;
    for (int b = (int)lane_b; b < n_blk; b += 4) {
        __global const uchar* blk = r + (size_t)b * 34u;
        float dw = f16_to_f32(load_u16_a2(blk));
        int q4 = (int)load_u32_from_u16(blk + 2u + (lane_q << 2));
        __global const block_q8_1* xb = xq + b;
        int x4 = *(__global const int*)(xb->qs + (lane_q << 2));
        acc += dw * xb->d * (float)dot4_ii(q4, x4, 0);
    }
    acc = wave32_sum(acc);
    if (lane == 0u) y[row] = has_bias ? (acc + bias[row]) : acc;
}

// Q8_0 GEMV sudot4 NR=2 (2 rows/wave sharing xq registers — built for Muse-Glimmer 202048x6656 LM head!)
// Launch: grid=((M + 15) / 16, 1, 1), block=(256, 1, 1)
__kernel void gemv_q8_0_sd4_nr2(__global const uchar* __restrict W,
                                __global const block_q8_1* __restrict xq,
                                __global const float* __restrict bias,
                                __global float* __restrict y,
                                int M, int K, int has_bias) {
    uint wave = lid_x() >> 5;
    uint lane = lid_x() & 31u;
    int row0 = (int)(wid_x() * 16u + wave * 2u);
    if (row0 >= M) return;
    int do1 = (row0 + 1 < M);

    int n_blk = K >> 5;
    size_t rb = (size_t)n_blk * 34u;
    __global const uchar* r0 = W + (size_t)row0 * rb;
    __global const uchar* r1 = r0 + rb;
    uint lane_b = lane >> 3;
    uint lane_q = lane & 7u;
    uint qoff = 2u + (lane_q << 2);
    uint xoff = lane_q << 2;

    float a0 = 0.0f, a1 = 0.0f;
    for (int b = (int)lane_b; b < n_blk; b += 4) {
        __global const block_q8_1* xb = xq + b;
        int x4 = *(__global const int*)(xb->qs + xoff);
        float xd = xb->d;
        size_t off = (size_t)b * 34u;
        {
            __global const uchar* blk = r0 + off;
            float dw = f16_to_f32(load_u16_a2(blk));
            int q4 = (int)load_u32_from_u16(blk + qoff);
            a0 += dw * xd * (float)dot4_ii(q4, x4, 0);
        }
        if (do1) {
            __global const uchar* blk = r1 + off;
            float dw = f16_to_f32(load_u16_a2(blk));
            int q4 = (int)load_u32_from_u16(blk + qoff);
            a1 += dw * xd * (float)dot4_ii(q4, x4, 0);
        }
    }
    a0 = wave32_sum(a0);
    if (do1) a1 = wave32_sum(a1);
    if (lane == 0u) {
        y[row0] = has_bias ? (a0 + bias[row0]) : a0;
        if (do1) y[row0 + 1] = has_bias ? (a1 + bias[row0 + 1]) : a1;
    }
}

__kernel void gemm_q8_0_q8_1_b8(__global const uchar* __restrict W,
                                __global const block_q8_1* __restrict XQ,
                                __global const float* __restrict bias,
                                __global float* __restrict Y,
                                int N, int K, int M, int has_bias, int add_to_y) {
    uint wave = lid_x() >> 5;
    uint lane = lid_x() & 31u;
    int row = (int)(wid_x() * 8u + wave);
    int m0  = (int)(wid_y() * 8u);
    if (row >= N) return;

    int n_blk = K >> 5;
    __global const uchar* rw = W + (size_t)row * (size_t)n_blk * 34u;
    uint lane_b = lane >> 3;
    uint lane_q = lane & 7u;
    uint qoff = 2u + (lane_q << 2);
    uint xoff = lane_q << 2;
    int nm = M - m0;
    if (nm > 8) nm = 8;

    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int b = (int)lane_b; b < n_blk; b += 4) {
        __global const uchar* blk = rw + (size_t)b * 34u;
        float dw = f16_to_f32(load_u16_a2(blk));
        int q4 = (int)load_u32_from_u16(blk + qoff);
        for (int t = 0; t < nm; t++) {
            __global const block_q8_1* xb = XQ + (size_t)(m0 + t) * (size_t)n_blk + b;
            int x4 = *(__global const int*)(xb->qs + xoff);
            acc[t] += dw * xb->d * (float)dot4_ii(q4, x4, 0);
        }
    }
    for (int t = 0; t < nm; t++) {
        float s = wave32_sum(acc[t]);
        if (lane == 0u) {
            size_t oi = (size_t)(m0 + t) * (size_t)N + (size_t)row;
            if (has_bias) s += bias[row];
            Y[oi] = add_to_y ? (Y[oi] + s) : s;
        }
    }
}

__kernel void embed_q8_0_dyn(__global const uchar* __restrict embd_w,
                             __global const int* __restrict d_tok,
                             __global float* __restrict out,
                             int embd) {
    uint i = wid_x() * 256u + lid_x();
    if (i >= (uint)embd) return;
    int tok = d_tok[0];
    int n_blk = embd >> 5;
    int b = (int)(i >> 5);
    int r = (int)(i & 31u);
    __global const uchar* blk = embd_w + ((size_t)tok * (size_t)n_blk + (size_t)b) * 34u;
    float d = f16_to_f32(load_u16_a2(blk));
    out[i] = d * (float)((__global const char*)(blk + 2))[r];
}

__kernel void embed_q8_0_batch(__global const uchar* __restrict embd_w,
                               __global const int* __restrict toks,
                               __global float* __restrict out,
                               int embd, int M) {
    uint i = wid_x() * 256u + lid_x();
    uint m = wid_y();
    if (i >= (uint)embd || m >= (uint)M) return;
    int tok = toks[m];
    int n_blk = embd >> 5;
    int b = (int)(i >> 5);
    int r = (int)(i & 31u);
    __global const uchar* blk = embd_w + ((size_t)tok * (size_t)n_blk + (size_t)b) * 34u;
    float d = f16_to_f32(load_u16_a2(blk));
    out[(size_t)m * (size_t)embd + i] = d * (float)((__global const char*)(blk + 2))[r];
}

static inline float dequant_q4k_elem(__global const uchar* blk, int r) {
    uint dm_bits = load_u32_a4(blk);
    float d    = f16_to_f32((ushort)(dm_bits & 0xFFFFu));
    float dmin = f16_to_f32((ushort)(dm_bits >> 16));
    uint s0 = load_u32_a4(blk + 4);
    uint s1 = load_u32_a4(blk + 8);
    uint s2 = load_u32_a4(blk + 12);
    uint j = (uint)(r >> 5);        // 0..7
    uint c = j >> 1;                // 0..3
    uint hi = j & 1u;               // 0 low nibble, 1 high nibble
    uint l = (uint)(r & 31);        // 0..31
    uint sc, m;
    decode_k4_scale_min(j, s0, s1, s2, &sc, &m);
    uchar byte_v = blk[16 + (c << 5) + l];
    uint q = hi ? (uint)(byte_v >> 4) : (uint)(byte_v & 0x0Fu);
    return d * (float)sc * (float)q - dmin * (float)m;
}

__kernel void embed_q4k_dyn(__global const uchar* __restrict embd_w,
                            __global const int* __restrict d_tok,
                            __global float* __restrict out,
                            int embd) {
    uint i = wid_x() * 256u + lid_x();
    if (i >= (uint)embd) return;
    int tok = d_tok[0];
    int n_sb = embd >> 8;
    int sb = (int)(i >> 8);
    int r  = (int)(i & 255u);
    __global const uchar* blk = embd_w + ((size_t)tok * (size_t)n_sb + (size_t)sb) * 144u;
    out[i] = dequant_q4k_elem(blk, r);
}

__kernel void embed_q4k_batch(__global const uchar* __restrict embd_w,
                              __global const int* __restrict toks,
                              __global float* __restrict out,
                              int embd, int M) {
    uint i = wid_x() * 256u + lid_x();
    uint m = wid_y();
    if (i >= (uint)embd || m >= (uint)M) return;
    int tok = toks[m];
    int n_sb = embd >> 8;
    int sb = (int)(i >> 8);
    int r  = (int)(i & 255u);
    __global const uchar* blk = embd_w + ((size_t)tok * (size_t)n_sb + (size_t)sb) * 144u;
    out[(size_t)m * (size_t)embd + i] = dequant_q4k_elem(blk, r);
}

// =========================================================================
// 6. MAGMA v4 — FAST FP16 DEQUANT & BRIDGE KERNELS (FOR rocblas_hgemm WMMA!)
// =========================================================================

// Launch: grid=((total_sb + 7) / 8, 1, 1), block=(256, 1, 1)  (1 wave = 1 Q4_K superblock = 256 fp16)
__kernel void dequant_q4k_to_f16(__global const uchar* __restrict W,
                                 __global half* __restrict out,
                                 int total_sb) {
    int sb = (int)(wid_x() * 8u + (lid_x() >> 5));
    if (sb >= total_sb) return;
    uint lane = lid_x() & 31u;
    __global const uchar* blk = W + (size_t)sb * 144u;
    uint dm_bits = load_u32_a4(blk);
    float d    = f16_to_f32((ushort)(dm_bits & 0xFFFFu));
    float dmin = f16_to_f32((ushort)(dm_bits >> 16));
    uint s0 = load_u32_a4(blk + 4);
    uint s1 = load_u32_a4(blk + 8);
    uint s2 = load_u32_a4(blk + 12);

    uint c = lane >> 3;        // 0..3
    uint g = lane & 7u;        // 0..7 (4 bytes = 4 low + 4 high)
    uint l0 = g << 2;
    uint sc0, m0, sc1, m1;
    decode_k4_scale_min(c << 1,       s0, s1, s2, &sc0, &m0);
    decode_k4_scale_min((c << 1) + 1, s0, s1, s2, &sc1, &m1);
    float ds0 = d * (float)sc0, dm0 = dmin * (float)m0;
    float ds1 = d * (float)sc1, dm1 = dmin * (float)m1;

    uint qs4 = load_u32_a4(blk + 16 + (c << 5) + l0);
    __global half* ob0 = out + (size_t)sb * 256u + ((c << 1) << 5) + l0;
    __global half* ob1 = ob0 + 32;
    ushort4 h0, h1;
    h0.x = as_ushort((half)(ds0 * (float)(qs4 & 0x0Fu) - dm0));
    h0.y = as_ushort((half)(ds0 * (float)((qs4 >> 8) & 0x0Fu) - dm0));
    h0.z = as_ushort((half)(ds0 * (float)((qs4 >> 16) & 0x0Fu) - dm0));
    h0.w = as_ushort((half)(ds0 * (float)((qs4 >> 24) & 0x0Fu) - dm0));
    h1.x = as_ushort((half)(ds1 * (float)((qs4 >> 4) & 0x0Fu) - dm1));
    h1.y = as_ushort((half)(ds1 * (float)((qs4 >> 12) & 0x0Fu) - dm1));
    h1.z = as_ushort((half)(ds1 * (float)((qs4 >> 20) & 0x0Fu) - dm1));
    h1.w = as_ushort((half)(ds1 * (float)((qs4 >> 28) & 0x0Fu) - dm1));
    *(__global ushort4*)ob0 = h0;
    *(__global ushort4*)ob1 = h1;
}

// Launch: grid=((total_sb + 7) / 8, 1, 1), block=(256, 1, 1)  (1 wave = 1 Q6_K superblock = 256 fp16)
__kernel void dequant_q6k_to_f16(__global const uchar* __restrict W,
                                 __global half* __restrict out,
                                 int total_sb) {
    int sb = (int)(wid_x() * 8u + (lid_x() >> 5));
    if (sb >= total_sb) return;
    uint l = lid_x() & 31u;
    uint is = l >> 4;
    __global const uchar* blk = W + (size_t)sb * 210u;
    float d = f16_to_f32(load_u16_a2(blk + 208));
    __global half* base = out + (size_t)sb * 256u;

    #pragma unroll
    for (int n = 0; n < 2; n++) {
        __global const uchar* ql = blk + n * 64;
        __global const uchar* qh = blk + 128 + n * 32;
        __global const char*  sc = (__global const char*)(blk + 192 + n * 8);
        uchar ql0 = ql[l];
        uchar ql1 = ql[l + 32];
        uchar qhv = qh[l];
        int q0 = (int)((ql0 & 0x0F) | (((qhv >> 0) & 3) << 4)) - 32;
        int q1 = (int)((ql1 & 0x0F) | (((qhv >> 2) & 3) << 4)) - 32;
        int q2 = (int)((ql0 >> 4)   | (((qhv >> 4) & 3) << 4)) - 32;
        int q3 = (int)((ql1 >> 4)   | (((qhv >> 6) & 3) << 4)) - 32;
        __global half* ob = base + n * 128 + l;
        ob[0]  = (half)(d * (float)sc[is + 0] * (float)q0);
        ob[32] = (half)(d * (float)sc[is + 2] * (float)q1);
        ob[64] = (half)(d * (float)sc[is + 4] * (float)q2);
        ob[96] = (half)(d * (float)sc[is + 6] * (float)q3);
    }
}

// Launch: grid=((total_blk + 7) / 8, 1, 1), block=(256, 1, 1)  (1 wave = 1 Q8_0 block = 32 fp16)
__kernel void dequant_q8_0_to_f16(__global const uchar* __restrict W,
                                  __global half* __restrict out,
                                  int total_blk) {
    int b = (int)(wid_x() * 8u + (lid_x() >> 5));
    if (b >= total_blk) return;
    uint lane = lid_x() & 31u;
    __global const uchar* blk = W + (size_t)b * 34u;
    float d = f16_to_f32(load_u16_a2(blk));
    char q = ((__global const char*)(blk + 2))[lane];
    out[(size_t)b * 32u + lane] = (half)(d * (float)q);
}

__kernel void f32_to_f16_vec(__global const float* __restrict src,
                             __global half* __restrict dst,
                             int n) {
    uint i = wid_x() * 256u + lid_x();
    if (i < (uint)n) dst[i] = (half)src[i];
}

__kernel void f16_to_f32_vec(__global const half* __restrict src,
                             __global float* __restrict dst,
                             int n) {
    uint i = wid_x() * 256u + lid_x();
    if (i < (uint)n) dst[i] = (float)src[i];
}

__kernel void f16_to_f32_bias(__global const half* __restrict src,
                              __global const float* __restrict bias,
                              __global float* __restrict dst,
                              int N, int M, int has_bias) {
    uint i = wid_x() * 256u + lid_x();
    uint total = (uint)N * (uint)M;
    if (i >= total) return;
    float v = (float)src[i];
    if (has_bias) v += bias[i % (uint)N];
    dst[i] = v;
}

__kernel void f16_to_f32_add(__global const half* __restrict src,
                             __global float* __restrict dst,
                             int n) {
    uint i = wid_x() * 256u + lid_x();
    if (i < (uint)n) dst[i] += (float)src[i];
}

__kernel void f16_silu_mul_f32(__global const half* __restrict g,
                               __global const half* __restrict u,
                               __global float* __restrict out,
                               int n) {
    uint i = wid_x() * 256u + lid_x();
    if (i < (uint)n) out[i] = fast_silu((float)g[i]) * (float)u[i];
}

__kernel void f16_gate_sigmoid_mul_f32(__global float* __restrict x,
                                       __global const half* __restrict g,
                                       int n) {
    uint i = wid_x() * 256u + lid_x();
    if (i < (uint)n) {
        float gv = (float)g[i];
        x[i] *= 1.0f / (1.0f + fast_exp(-gv));
    }
}

// =========================================================================
// 7. MAGMA v4 — MUSE-GLIMMER OPS (UNIT RMSNORM, HEAD NORM, GATE, POST-NORM, SOFTCAP)
// =========================================================================

// Unit RMSNorm (no weight) across batch M: grid=(M, 1, 1), block=(256, 1, 1)
__kernel void rmsnorm_unit_batch(__global const float* __restrict x,
                                 __global float* __restrict y,
                                 int n, float eps) {
    __local float smem[8];
    uint m = wid_x();
    uint tid = lid_x();
    int n4 = n >> 2;
    __global const float4* x4 = (__global const float4*)(x + (size_t)m * (size_t)n);
    __global float4* y4 = (__global float4*)(y + (size_t)m * (size_t)n);
    float ss = 0.0f;
    for (int i = (int)tid; i < n4; i += 256) {
        float4 v = x4[i];
        ss += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    }
    ss = wg256_sum(ss, smem);
    float inv = fast_rsqrt(ss / (float)n + eps);
    for (int i = (int)tid; i < n4; i += 256) {
        y4[i] = x4[i] * inv;
    }
}

// Per-head in-place RMSNorm * w (works for head_dim=128 or 256): grid=(n_head, M, 1), block=(256, 1, 1)
__kernel void rmsnorm_heads_f32(__global float* __restrict x,
                                __global const float* __restrict w,
                                int n_head, int head_dim, float eps) {
    __local float smem[8];
    uint h = wid_x();
    uint m = wid_y();
    uint tid = lid_x();
    __global float* xh = x + ((size_t)m * (size_t)n_head + (size_t)h) * (size_t)head_dim;
    float ss = 0.0f;
    for (int i = (int)tid; i < head_dim; i += 256) {
        float v = xh[i];
        ss += v * v;
    }
    ss = wg256_sum(ss, smem);
    float inv = fast_rsqrt(ss / (float)head_dim + eps);
    for (int i = (int)tid; i < head_dim; i += 256) {
        xh[i] = xh[i] * inv * w[i];
    }
}

__kernel void mul_sigmoid_f32(__global float* __restrict x,
                              __global const float* __restrict gate,
                              int n) {
    uint i = wid_x() * 256u + lid_x();
    if (i < (uint)n) {
        float g = gate[i];
        x[i] *= 1.0f / (1.0f + fast_exp(-g));
    }
}

// res[m] += rms_norm(x[m], eps) * w  (grid=(M, 1, 1), block=(256, 1, 1))
__kernel void post_norm_add_f32(__global float* __restrict res,
                                __global const float* __restrict x,
                                __global const float* __restrict w,
                                int n, float eps) {
    __local float smem[8];
    uint m = wid_x();
    uint tid = lid_x();
    int n4 = n >> 2;
    __global float4* r4 = (__global float4*)(res + (size_t)m * (size_t)n);
    __global const float4* x4 = (__global const float4*)(x + (size_t)m * (size_t)n);
    __global const float4* w4 = (__global const float4*)w;
    float ss = 0.0f;
    for (int i = (int)tid; i < n4; i += 256) {
        float4 v = x4[i];
        ss += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    }
    ss = wg256_sum(ss, smem);
    float inv = fast_rsqrt(ss / (float)n + eps);
    for (int i = (int)tid; i < n4; i += 256) {
        r4[i] += x4[i] * inv * w4[i];
    }
}

static inline float fast_tanh(float x) {
    float ax = x >= 0.0f ? x : -x;
    if (ax > 10.0f) return x >= 0.0f ? 1.0f : -1.0f;
    float t = fast_exp(-2.0f * ax);
    float th = (1.0f - t) / (1.0f + t);
    return x >= 0.0f ? th : -th;
}

__kernel void softcap_scale_logits(__global float* __restrict logits,
                                   int n, float scale, float softcap) {
    uint i = wid_x() * 256u + lid_x();
    if (i >= (uint)n) return;
    float v = logits[i] * scale;
    if (softcap > 0.0f) {
        v = softcap * fast_tanh(v / softcap);
    }
    logits[i] = v;
}

// =========================================================================
// 8. MAGMA v4 — QWEN3.8 (qwen35) PARTIAL ROPE, Q+GATE SPLIT, GATED DELTANET
// =========================================================================

// Split interleaved [Q_h(hd), gate_h(hd)] rows into contiguous Q and gate tensors.
// Launch: grid=(n_head, M, 1), block=(256, 1, 1)
__kernel void split_q_gate_f32(__global const float* __restrict qg,
                               __global float* __restrict q_out,
                               __global float* __restrict gate_out,
                               int n_head, int head_dim) {
    uint h = wid_x();
    uint m = wid_y();
    uint tid = lid_x();
    size_t row_in = ((size_t)m * (size_t)n_head + (size_t)h) * (size_t)(head_dim * 2);
    size_t row_out = ((size_t)m * (size_t)n_head + (size_t)h) * (size_t)head_dim;
    for (int i = (int)tid; i < head_dim; i += 256) {
        q_out[row_out + i] = qg[row_in + i];
        gate_out[row_out + i] = qg[row_in + head_dim + i];
    }
}

// Partial RoPE + FP16 KV-cache store (handles n_rot <= head_dim, e.g. Qwen3.8 n_rot=64 of head_dim=256!)
// Launch: grid=(n_head, 1, 1), block=(head_dim, 1, 1)  (head_dim <= 256)
__kernel void rope_kv_store_partial_f16_dyn(__global float* __restrict q,
                                            __global const float* __restrict k_in,
                                            __global const float* __restrict v_in,
                                            __global half* __restrict k_cache,
                                            __global half* __restrict v_cache,
                                            __global const int* __restrict d_pos,
                                            int n_head, int n_kv_head, int head_dim,
                                            int n_rot, int max_ctx, float freq_base,
                                            int rope_mode) {
    int h = (int)wid_x();
    int i = (int)lid_x();
    if (i >= head_dim || h >= n_head) return;

    int pos = d_pos[0];
    int half_rot = n_rot >> 1;
    size_t kv_off = ((size_t)h * (size_t)max_ctx + kv_slot(pos, max_ctx)) * (size_t)head_dim;
    if (h < n_kv_head) {
        v_cache[kv_off + i] = (half)v_in[h * head_dim + i];
    }
    if (i < half_rot) {
        float freq = __builtin_exp2f(-((float)(2 * i) / (float)n_rot) * __builtin_log2f(freq_base));
        float angle = (float)pos * freq;
        float cs = __builtin_cosf(angle);
        float sn = __builtin_sinf(angle);
        int i0 = (rope_mode == 0) ? i : (2 * i);
        int i1 = (rope_mode == 0) ? (i + half_rot) : (2 * i + 1);
        __global float* qh = q + h * head_dim;
        float q0 = qh[i0], q1 = qh[i1];
        qh[i0] = q0 * cs - q1 * sn;
        qh[i1] = q0 * sn + q1 * cs;
        if (h < n_kv_head) {
            __global const float* kh = k_in + h * head_dim;
            float k0 = kh[i0], k1 = kh[i1];
            k_cache[kv_off + i0] = (half)(k0 * cs - k1 * sn);
            k_cache[kv_off + i1] = (half)(k0 * sn + k1 * cs);
        }
    } else if (i >= n_rot && h < n_kv_head) {
        k_cache[kv_off + i] = (half)k_in[h * head_dim + i];
    }
}

// Batched Partial RoPE + FP16 KV-cache store
// Launch: grid=(n_head, M, 1), block=(head_dim, 1, 1)
__kernel void rope_kv_store_partial_f16_batch(__global float* __restrict q,
                                              __global const float* __restrict k_in,
                                              __global const float* __restrict v_in,
                                              __global half* __restrict k_cache,
                                              __global half* __restrict v_cache,
                                              int start_pos, int n_head, int n_kv_head,
                                              int head_dim, int n_rot, int max_ctx,
                                              float freq_base, int rope_mode) {
    int h = (int)wid_x();
    int m = (int)wid_y();
    int i = (int)lid_x();
    if (i >= head_dim || h >= n_head) return;

    int pos = start_pos + m;
    int half_rot = n_rot >> 1;
    int q_dim = n_head * head_dim;
    int kv_dim = n_kv_head * head_dim;
    size_t kv_off = ((size_t)h * (size_t)max_ctx + kv_slot(pos, max_ctx)) * (size_t)head_dim;
    if (h < n_kv_head) {
        v_cache[kv_off + i] = (half)v_in[(size_t)m * kv_dim + h * head_dim + i];
    }
    if (i < half_rot) {
        float freq = __builtin_exp2f(-((float)(2 * i) / (float)n_rot) * __builtin_log2f(freq_base));
        float angle = (float)pos * freq;
        float cs = __builtin_cosf(angle);
        float sn = __builtin_sinf(angle);
        int i0 = (rope_mode == 0) ? i : (2 * i);
        int i1 = (rope_mode == 0) ? (i + half_rot) : (2 * i + 1);
        __global float* qh = q + (size_t)m * q_dim + h * head_dim;
        float q0 = qh[i0], q1 = qh[i1];
        qh[i0] = q0 * cs - q1 * sn;
        qh[i1] = q0 * sn + q1 * cs;
        if (h < n_kv_head) {
            __global const float* kh = k_in + (size_t)m * kv_dim + h * head_dim;
            float k0 = kh[i0], k1 = kh[i1];
            k_cache[kv_off + i0] = (half)(k0 * cs - k1 * sn);
            k_cache[kv_off + i1] = (half)(k0 * sn + k1 * cs);
        }
    } else if (i >= n_rot && h < n_kv_head) {
        k_cache[kv_off + i] = (half)k_in[(size_t)m * kv_dim + h * head_dim + i];
    }
}

// Depthwise causal conv1d (kernel=4) + SiLU + state update (decode M=1)
// Launch: grid=((conv_dim + 255) / 256, 1, 1), block=(256, 1, 1)
__kernel void ssm_conv1d_silu_step(__global const float* __restrict qkv_in,
                                   __global float* __restrict conv_state,
                                   __global const float* __restrict conv_w,
                                   __global float* __restrict conv_out,
                                   int conv_dim) {
    int c = (int)(wid_x() * 256u + lid_x());
    if (c >= conv_dim) return;
    __global float* st = conv_state + c * 3;
    __global const float* w = conv_w + c * 4;
    float s0 = st[0], s1 = st[1], s2 = st[2];
    float x0 = qkv_in[c];
    float acc = s0 * w[0] + s1 * w[1] + s2 * w[2] + x0 * w[3];
    conv_out[c] = fast_silu(acc);
    st[0] = s1;
    st[1] = s2;
    st[2] = x0;
}

// Depthwise causal conv1d (kernel=4) + SiLU + state update (prefill M tokens)
// Launch: grid=((conv_dim + 255) / 256, 1, 1), block=(256, 1, 1)
__kernel void ssm_conv1d_silu_batch(__global const float* __restrict qkv_in,
                                    __global float* __restrict conv_state,
                                    __global const float* __restrict conv_w,
                                    __global float* __restrict conv_out,
                                    int conv_dim, int M) {
    int c = (int)(wid_x() * 256u + lid_x());
    if (c >= conv_dim) return;
    __global float* st = conv_state + c * 3;
    __global const float* w = conv_w + c * 4;
    float s0 = st[0], s1 = st[1], s2 = st[2];
    float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    for (int t = 0; t < M; t++) {
        size_t idx = (size_t)t * (size_t)conv_dim + (size_t)c;
        float x0 = qkv_in[idx];
        float acc = s0 * w0 + s1 * w1 + s2 * w2 + x0 * w3;
        conv_out[idx] = fast_silu(acc);
        s0 = s1;
        s1 = s2;
        s2 = x0;
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

// Compute beta = sigmoid(beta_raw) and g = ssm_a * softplus(alpha_raw + ssm_dt)
// Launch: grid=((M * H_v + 63) / 64, 1, 1), block=(64, 1, 1)
__kernel void ssm_gate_beta_f32(__global const float* __restrict beta_raw,
                                __global const float* __restrict alpha_raw,
                                __global const float* __restrict ssm_dt,
                                __global const float* __restrict ssm_a,
                                __global float* __restrict beta_out,
                                __global float* __restrict g_out,
                                int H_v, int M) {
    int i = (int)(wid_x() * 64u + lid_x());
    int total = H_v * M;
    if (i >= total) return;
    int hv = i % H_v;
    float br = beta_raw[i];
    beta_out[i] = 1.0f / (1.0f + fast_exp(-br));
    float ab = alpha_raw[i] + ssm_dt[hv];
    float sp = (ab > 20.0f) ? ab : log(1.0f + fast_exp(ab));
    g_out[i] = ssm_a[hv] * sp;
}

// Gated DeltaNet recurrent step & batch (1 wave per state row j, 4 floats/lane IN REGISTERS!)
// State shape: [H_v, S_v=128, S_v=128] row-major -> s[iv, j, i].
// For M > 1, state s0..s3 stays in registers across ALL M tokens (ZERO intermediate state traffic!).
// Launch: grid=(H_v, 16, 1), block=(256, 1, 1)  (16 WGs * 8 waves = 128 rows per v-head!)
__kernel void gated_delta_net_batch(__global const float* __restrict conv_qkv,
                                    __global const float* __restrict g_arr,
                                    __global const float* __restrict beta_arr,
                                    __global float* __restrict ssm_state,
                                    __global float* __restrict out,
                                    int H_k, int H_v, int S_v,
                                    int M, float l2_eps, int head_mode) {
    int iv = (int)wid_x();
    int wave = (int)(lid_x() >> 5);
    int lane = (int)(lid_x() & 31u);
    int j = (int)(wid_y() * 8u + (uint)wave);
    if (iv >= H_v || j >= S_v) return;

    int iq = (head_mode == 0) ? (iv % H_k) : (iv / (H_v / H_k));
    int conv_dim = 2 * H_k * S_v + H_v * S_v;
    int q_off = iq * S_v;
    int k_off = H_k * S_v + iq * S_v;
    int v_off = 2 * H_k * S_v + iv * S_v;
    float inv_sqrt_dk = fast_rsqrt((float)S_v);

    __global float* srow = ssm_state + ((size_t)iv * (size_t)S_v + (size_t)j) * (size_t)S_v;
    // S_v == 128 -> 4 floats/lane (coalesced 32-lane loads!)
    float s0 = srow[lane + 0];
    float s1 = srow[lane + 32];
    float s2 = srow[lane + 64];
    float s3 = srow[lane + 96];

    for (int t = 0; t < M; t++) {
        __global const float* row_qkv = conv_qkv + (size_t)t * (size_t)conv_dim;
        __global const float* qp = row_qkv + q_off;
        __global const float* kp = row_qkv + k_off;
        float q0 = qp[lane + 0], q1 = qp[lane + 32], q2 = qp[lane + 64], q3 = qp[lane + 96];
        float k0 = kp[lane + 0], k1 = kp[lane + 32], k2 = kp[lane + 64], k3 = kp[lane + 96];
        float q_norm = fast_rsqrt(wave32_sum(q0*q0 + q1*q1 + q2*q2 + q3*q3) + l2_eps);
        float k_norm = fast_rsqrt(wave32_sum(k0*k0 + k1*k1 + k2*k2 + k3*k3) + l2_eps);
        q0 *= q_norm; q1 *= q_norm; q2 *= q_norm; q3 *= q_norm;
        k0 *= k_norm; k1 *= k_norm; k2 *= k_norm; k3 *= k_norm;

        float g_val = g_arr[(size_t)t * (size_t)H_v + (size_t)iv];
        float b_val = beta_arr[(size_t)t * (size_t)H_v + (size_t)iv];
        float decay = fast_exp(g_val);
        float v_j = row_qkv[v_off + j];

        s0 *= decay; s1 *= decay; s2 *= decay; s3 *= decay;
        float kv = wave32_sum(s0*k0 + s1*k1 + s2*k2 + s3*k3);
        float delta = (v_j - kv) * b_val;
        s0 += k0 * delta; s1 += k1 * delta; s2 += k2 * delta; s3 += k3 * delta;
        float o_j = wave32_sum(s0*q0 + s1*q1 + s2*q2 + s3*q3) * inv_sqrt_dk;
        if (lane == 0) {
            out[((size_t)t * (size_t)H_v + (size_t)iv) * (size_t)S_v + (size_t)j] = o_j;
        }
    }

    srow[lane + 0]  = s0;
    srow[lane + 32] = s1;
    srow[lane + 64] = s2;
    srow[lane + 96] = s3;
}

// Per-head RMSNorm * w * silu(gate): grid=(n_head, M, 1), block=(256, 1, 1)
__kernel void rmsnorm_gated_silu_f32(__global const float* __restrict x,
                                     __global const float* __restrict w,
                                     __global const float* __restrict gate,
                                     __global float* __restrict out,
                                     int n_head, int head_dim, float eps) {
    __local float smem[8];
    uint h = wid_x();
    uint m = wid_y();
    uint tid = lid_x();
    size_t off = ((size_t)m * (size_t)n_head + (size_t)h) * (size_t)head_dim;
    __global const float* xh = x + off;
    __global const float* gh = gate + off;
    __global float* oh = out + off;
    float ss = 0.0f;
    for (int i = (int)tid; i < head_dim; i += 256) {
        float v = xh[i];
        ss += v * v;
    }
    ss = wg256_sum(ss, smem);
    float inv = fast_rsqrt(ss / (float)head_dim + eps);
    for (int i = (int)tid; i < head_dim; i += 256) {
        oh[i] = (xh[i] * inv * w[i]) * fast_silu(gh[i]);
    }
}

// =========================================================================
// 9. MAGMA v5 — ULTRA-FUSED LOW-LATENCY DECODE KERNELS (RDNA3 gfx1100!)
// =========================================================================

// 1024-thread (32-wave) register-cached RMSNorm + Q8_1 for n <= 8192 (1 global read!)
// Launch: grid=(1, 1, 1), block=(1024, 1, 1)
__kernel __attribute__((amdgpu_flat_work_group_size(1024, 1024)))
void rmsnorm_q8_1_fast(__global const float* __restrict x,
                                __global const float* __restrict w,
                                __global block_q8_1* __restrict yq,
                                int n, float eps) {
    __local float smem[32];
    uint tid = lid_x();
    uint wave = tid >> 5;
    uint lane = tid & 31u;
    int n_blocks = n >> 5;

    float vr[8];
    float ss = 0.0f;
    int nb_per = (n_blocks + 31) >> 5; // <= 8 for n <= 8192 (7 for 6656, 5 for 5120, 2 for 2048!)
    for (int k = 0; k < nb_per; k++) {
        int b = (int)wave + k * 32;
        float v = (b < n_blocks) ? x[(b << 5) + (int)lane] : 0.0f;
        vr[k] = v;
        ss += v * v;
    }
    ss = wg1024_sum(ss, smem);
    float inv = fast_rsqrt(ss / (float)n + eps);
    for (int k = 0; k < nb_per; k++) {
        int b = (int)wave + k * 32;
        if (b < n_blocks) {
            int idx = (b << 5) + (int)lane;
            float v = vr[k] * inv * w[idx];
            float amax = wave32_max(v >= 0.0f ? v : -v);
            float sum = wave32_sum(v);
            float d = amax * (1.0f / 127.0f);
            float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            yq[b].qs[lane] = q8_round(v * id);
            if (lane == 0u) { yq[b].d = d; yq[b].s = sum; }
        }
    }
}

// 1024-thread register-cached Residual Add + RMSNorm + Q8_1 for n <= 8192 (1 global read!)
// Launch: grid=(1, 1, 1), block=(1024, 1, 1)
__kernel __attribute__((amdgpu_flat_work_group_size(1024, 1024)))
void add_rmsnorm_q8_1_fast(__global float* __restrict x,
                                    __global const float* __restrict res,
                                    __global const float* __restrict w,
                                    __global block_q8_1* __restrict yq,
                                    int n, float eps) {
    __local float smem[32];
    uint tid = lid_x();
    uint wave = tid >> 5;
    uint lane = tid & 31u;
    int n_blocks = n >> 5;

    float vr[8];
    float ss = 0.0f;
    int nb_per = (n_blocks + 31) >> 5;
    for (int k = 0; k < nb_per; k++) {
        int b = (int)wave + k * 32;
        float v = 0.0f;
        if (b < n_blocks) {
            int idx = (b << 5) + (int)lane;
            v = x[idx] + res[idx];
            x[idx] = v;
        }
        vr[k] = v;
        ss += v * v;
    }
    ss = wg1024_sum(ss, smem);
    float inv = fast_rsqrt(ss / (float)n + eps);
    for (int k = 0; k < nb_per; k++) {
        int b = (int)wave + k * 32;
        if (b < n_blocks) {
            int idx = (b << 5) + (int)lane;
            float v = vr[k] * inv * w[idx];
            float amax = wave32_max(v >= 0.0f ? v : -v);
            float sum = wave32_sum(v);
            float d = amax * (1.0f / 127.0f);
            float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            yq[b].qs[lane] = q8_round(v * id);
            if (lane == 0u) { yq[b].d = d; yq[b].s = sum; }
        }
    }
}

// FUSED Muse-Glimmer Post-Norm + Residual Add + Next Pre-Norm + Q8_1 (209 launches -> 105!)
// Computes: x_new = x + rms_norm(out, eps_post) * w_post; yq = q8_1(rms_norm(x_new, eps_next) * w_next)
// Launch: grid=(1, 1, 1), block=(1024, 1, 1), n <= 8192
__kernel __attribute__((amdgpu_flat_work_group_size(1024, 1024)))
void post_norm_add_rmsnorm_q8_1(__global float* __restrict x,
                                         __global const float* __restrict out,
                                         __global const float* __restrict w_post,
                                         __global const float* __restrict w_next,
                                         __global block_q8_1* __restrict yq,
                                         int n, float eps_post, float eps_next) {
    __local float smem_o[32];
    __local float smem_x[32];
    uint tid = lid_x();
    uint wave = tid >> 5;
    uint lane = tid & 31u;
    int n_blocks = n >> 5;
    int nb_per = (n_blocks + 31) >> 5;

    float xr[8];
    float orv[8];
    float ss_o = 0.0f;
    for (int k = 0; k < nb_per; k++) {
        int b = (int)wave + k * 32;
        if (b < n_blocks) {
            int idx = (b << 5) + (int)lane;
            xr[k] = x[idx];
            float ov = out[idx];
            orv[k] = ov;
            ss_o += ov * ov;
        } else {
            xr[k] = 0.0f;
            orv[k] = 0.0f;
        }
    }
    ss_o = wg1024_sum(ss_o, smem_o);
    float inv_post = fast_rsqrt(ss_o / (float)n + eps_post);

    float ss_x = 0.0f;
    for (int k = 0; k < nb_per; k++) {
        int b = (int)wave + k * 32;
        if (b < n_blocks) {
            int idx = (b << 5) + (int)lane;
            float xn = xr[k] + orv[k] * inv_post * w_post[idx];
            x[idx] = xn;
            xr[k] = xn;
            ss_x += xn * xn;
        }
    }
    ss_x = wg1024_sum(ss_x, smem_x);
    float inv_next = fast_rsqrt(ss_x / (float)n + eps_next);

    for (int k = 0; k < nb_per; k++) {
        int b = (int)wave + k * 32;
        if (b < n_blocks) {
            int idx = (b << 5) + (int)lane;
            float v = xr[k] * inv_next * w_next[idx];
            float amax = wave32_max(v >= 0.0f ? v : -v);
            float sum = wave32_sum(v);
            float d = amax * (1.0f / 127.0f);
            float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            yq[b].qs[lane] = q8_round(v * id);
            if (lane == 0u) { yq[b].d = d; yq[b].s = sum; }
        }
    }
}

// FUSED Q + K + V + attn_gate (Muse-Glimmer: 4096+256+256+4096=8704 rows in ONE launch!)
// Launch: grid=((q_dim + 2*kv_dim + gate_dim + 7) / 8, 1, 1), block=(256, 1, 1)
__kernel void fused_qkvg_u4(__global const uchar* __restrict Wq,
                            __global const uchar* __restrict Wk,
                            __global const uchar* __restrict Wv,
                            __global const uchar* __restrict Wg,
                            __global const block_q8_1* __restrict xq,
                            __global float* __restrict q_out,
                            __global float* __restrict k_out,
                            __global float* __restrict v_out,
                            __global float* __restrict g_out,
                            int q_dim, int kv_dim, int gate_dim, int K,
                            int wk_type, int wv_type) {
    uint wave = lid_x() >> 5;
    uint lane = lid_x() & 31u;
    int g_row = (int)(wid_x() * 8u + wave);
    int total = q_dim + 2 * kv_dim + gate_dim;
    if (g_row >= total) return;

    int n_sb = K >> 8;
    int ttype;
    __global const uchar* row_ptr;
    __global float* out_ptr;

    if (g_row < q_dim) {
        ttype = 12;
        row_ptr = Wq + (size_t)g_row * (size_t)n_sb * 144u;
        out_ptr = q_out + g_row;
    } else if (g_row < q_dim + kv_dim) {
        int r = g_row - q_dim;
        ttype = wk_type;
        size_t rb = (ttype == 12) ? ((size_t)n_sb * 144u) : ((ttype == 14) ? ((size_t)n_sb * 210u) : ((size_t)(K >> 5) * 34u));
        row_ptr = Wk + (size_t)r * rb;
        out_ptr = k_out + r;
    } else if (g_row < q_dim + 2 * kv_dim) {
        int r = g_row - q_dim - kv_dim;
        ttype = wv_type;
        size_t rb = (ttype == 12) ? ((size_t)n_sb * 144u) : ((ttype == 14) ? ((size_t)n_sb * 210u) : ((size_t)(K >> 5) * 34u));
        row_ptr = Wv + (size_t)r * rb;
        out_ptr = v_out + r;
    } else {
        int r = g_row - q_dim - 2 * kv_dim;
        ttype = 12;
        row_ptr = Wg + (size_t)r * (size_t)n_sb * 144u;
        out_ptr = g_out + r;
    }

    float acc = 0.0f;
    if (ttype == 12) {
        uint lane_sb = lane >> 3;
        uint lane_q  = lane & 7u;
        for (int sb = (int)lane_sb; sb < n_sb; sb += 4) {
            acc += dot_q4k_q8_1_lane16(row_ptr + (size_t)sb * 144u, xq + (sb << 3), lane_q);
        }
    } else if (ttype == 14) {
        uint lane_sb = lane >> 4;
        uint lane_k  = lane & 15u;
        for (int sb = (int)lane_sb; sb < n_sb; sb += 2) {
            acc += dot_q6k_q8_1_lane16(row_ptr + (size_t)sb * 210u, xq + (sb << 3), lane_k);
        }
    } else {
        int n_blk = K >> 5;
        uint lane_b = lane >> 3;
        uint lane_q = lane & 7u;
        for (int b = (int)lane_b; b < n_blk; b += 4) {
            __global const uchar* blk = row_ptr + (size_t)b * 34u;
            float dw = f16_to_f32(load_u16_a2(blk));
            int q4 = (int)load_u32_from_u16(blk + 2u + (lane_q << 2));
            __global const block_q8_1* xb = xq + b;
            int x4 = *(__global const int*)(xb->qs + (lane_q << 2));
            acc += dw * xb->d * (float)dot4_ii(q4, x4, 0);
        }
    }
    acc = wave32_sum(acc);
    if (lane == 0u) *out_ptr = acc;
}

// FUSED Qwen3.8 DeltaNet projections: w_qkv + ssm_gate + ssm_beta + ssm_alpha in ONE launch!
// Launch: grid=((conv_dim + inner_size + 2*dt_rank + 7) / 8, 1, 1), block=(256, 1, 1)
__kernel void fused_deltanet_proj_u4(__global const uchar* __restrict W_qkv,
                                     __global const uchar* __restrict W_gate,
                                     __global const uchar* __restrict W_beta,
                                     __global const uchar* __restrict W_alpha,
                                     __global const block_q8_1* __restrict xq,
                                     __global float* __restrict qkv_out,
                                     __global float* __restrict gate_out,
                                     __global float* __restrict beta_out,
                                     __global float* __restrict alpha_out,
                                     int conv_dim, int inner_size, int dt_rank, int K,
                                     int wqkv_type, int wgate_type) {
    uint wave = lid_x() >> 5;
    uint lane = lid_x() & 31u;
    int g_row = (int)(wid_x() * 8u + wave);
    int total = conv_dim + inner_size + 2 * dt_rank;
    if (g_row >= total) return;

    int n_sb = K >> 8;
    int ttype;
    __global const uchar* row_ptr;
    __global float* out_ptr;

    if (g_row < conv_dim) {
        ttype = wqkv_type;
        size_t rb = (ttype == 12) ? ((size_t)n_sb * 144u) : ((size_t)n_sb * 210u);
        row_ptr = W_qkv + (size_t)g_row * rb;
        out_ptr = qkv_out + g_row;
    } else if (g_row < conv_dim + inner_size) {
        int r = g_row - conv_dim;
        ttype = wgate_type;
        size_t rb = (ttype == 12) ? ((size_t)n_sb * 144u) : ((size_t)n_sb * 210u);
        row_ptr = W_gate + (size_t)r * rb;
        out_ptr = gate_out + r;
    } else if (g_row < conv_dim + inner_size + dt_rank) {
        int r = g_row - conv_dim - inner_size;
        ttype = 12;
        row_ptr = W_beta + (size_t)r * (size_t)n_sb * 144u;
        out_ptr = beta_out + r;
    } else {
        int r = g_row - conv_dim - inner_size - dt_rank;
        ttype = 12;
        row_ptr = W_alpha + (size_t)r * (size_t)n_sb * 144u;
        out_ptr = alpha_out + r;
    }

    float acc = 0.0f;
    if (ttype == 12) {
        uint lane_sb = lane >> 3;
        uint lane_q  = lane & 7u;
        for (int sb = (int)lane_sb; sb < n_sb; sb += 4) {
            acc += dot_q4k_q8_1_lane16(row_ptr + (size_t)sb * 144u, xq + (sb << 3), lane_q);
        }
    } else {
        uint lane_sb = lane >> 4;
        uint lane_k  = lane & 15u;
        for (int sb = (int)lane_sb; sb < n_sb; sb += 2) {
            acc += dot_q6k_q8_1_lane16(row_ptr + (size_t)sb * 210u, xq + (sb << 3), lane_k);
        }
    }
    acc = wave32_sum(acc);
    if (lane == 0u) *out_ptr = acc;
}

// FUSED QK-Norm + (Full or Partial) RoPE + FP16 KV-Cache Store in ONE launch! (156 launches -> 52!)
// Supports head_dim=128 (Muse, block=128) and head_dim=256 (Qwen3.8, block=256), n_rot <= head_dim.
// Launch: grid=(n_head, 1, 1), block=(head_dim, 1, 1)
__kernel void qknorm_rope_kv_store_f16_dyn(__global float* __restrict q,
                                           __global const float* __restrict k_in,
                                           __global const float* __restrict v_in,
                                           __global const float* __restrict q_norm,
                                           __global const float* __restrict k_norm,
                                           __global half* __restrict k_cache,
                                           __global half* __restrict v_cache,
                                           __global const int* __restrict d_pos,
                                           int n_head, int n_kv_head, int head_dim,
                                           int n_rot, int max_ctx, float freq_base,
                                           int rope_mode, float eps) {
    __local float smem_q[8];
    __local float smem_k[8];
    __local float s_q[256];
    __local float s_k[256];

    int h = (int)wid_x();
    int i = (int)lid_x();
    int wave = i >> 5;
    int lane = i & 31;
    int n_waves = head_dim >> 5;
    if (h >= n_head || i >= head_dim) return;

    // 1. Q head RMSNorm * q_norm -> s_q[i]
    __global float* qh = q + h * head_dim;
    float qv = qh[i];
    float qs = wave32_sum(qv * qv);
    if (lane == 0) smem_q[wave] = qs;
    wg_sync();
    if (wave == 0) {
        float tot = (lane < n_waves) ? smem_q[lane] : 0.0f;
        tot = wave32_sum(tot);
        if (lane == 0) smem_q[0] = fast_rsqrt(tot / (float)head_dim + eps);
    }
    wg_sync();
    s_q[i] = qv * smem_q[0] * q_norm[i];

    // 2. K head RMSNorm * k_norm -> s_k[i] (only for h < n_kv_head; separate smem_k avoids Q/K race!)
    int pos = d_pos[0];
    size_t kv_off = ((size_t)h * (size_t)max_ctx + kv_slot(pos, max_ctx)) * (size_t)head_dim;
    if (h < n_kv_head) {
        float kv = k_in[h * head_dim + i];
        v_cache[kv_off + i] = (half)v_in[h * head_dim + i];
        float ks = wave32_sum(kv * kv);
        if (lane == 0) smem_k[wave] = ks;
        wg_sync();
        if (wave == 0) {
            float tot = (lane < n_waves) ? smem_k[lane] : 0.0f;
            tot = wave32_sum(tot);
            if (lane == 0) smem_k[0] = fast_rsqrt(tot / (float)head_dim + eps);
        }
        wg_sync();
        s_k[i] = kv * smem_k[0] * k_norm[i];
    }
    wg_sync();

    // 3. Apply RoPE (full if n_rot == head_dim, else partial) and write back!
    int half_rot = n_rot >> 1;
    if (i < half_rot) {
        float freq = __builtin_exp2f(-((float)(2 * i) / (float)n_rot) * __builtin_log2f(freq_base));
        float angle = (float)pos * freq;
        float cs = __builtin_cosf(angle);
        float sn = __builtin_sinf(angle);
        int i0 = (rope_mode == 0) ? i : (2 * i);
        int i1 = (rope_mode == 0) ? (i + half_rot) : (2 * i + 1);
        float q0 = s_q[i0], q1 = s_q[i1];
        qh[i0] = q0 * cs - q1 * sn;
        qh[i1] = q0 * sn + q1 * cs;
        if (h < n_kv_head) {
            float k0 = s_k[i0], k1 = s_k[i1];
            k_cache[kv_off + i0] = (half)(k0 * cs - k1 * sn);
            k_cache[kv_off + i1] = (half)(k0 * sn + k1 * cs);
        }
    } else if (i >= n_rot) {
        qh[i] = s_q[i];
        if (h < n_kv_head) {
            k_cache[kv_off + i] = (half)s_k[i];
        }
    }
}

// FUSED mul_sigmoid(attn, gate) + quantize_q8_1 (ZERO intermediate attn write!)
// Launch: grid=((n + 255) / 256, 1, 1), block=(256, 1, 1)
__kernel void mul_sigmoid_quantize_q8_1(__global const float* __restrict x,
                                        __global const float* __restrict gate,
                                        __global block_q8_1* __restrict yq,
                                        int n) {
    uint bid = wid_x() * 8u + (lid_x() >> 5);
    uint lane = lid_x() & 31u;
    uint idx = bid * 32u + lane;
    if (idx >= (uint)n) return;
    float g = gate[idx];
    float v = x[idx] * (1.0f / (1.0f + fast_exp(-g)));
    float amax = wave32_max(v >= 0.0f ? v : -v);
    float sum = wave32_sum(v);
    float d = amax * (1.0f / 127.0f);
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    yq[bid].qs[lane] = q8_round(v * id);
    if (lane == 0u) { yq[bid].d = d; yq[bid].s = sum; }
}

// FUSED Qwen3.8 rmsnorm_gated_silu + quantize_q8_1 (head_dim=128 -> 4 Q8_1 blocks/head!)
// Launch: grid=(n_head, 1, 1), block=(128, 1, 1)
__kernel void rmsnorm_gated_silu_q8_1(__global const float* __restrict x,
                                      __global const float* __restrict w,
                                      __global const float* __restrict gate,
                                      __global block_q8_1* __restrict yq,
                                      int n_head, float eps) {
    __local float smem[4];
    uint h = wid_x();
    uint tid = lid_x();
    uint wave = tid >> 5;
    uint lane = tid & 31u;
    size_t idx = (size_t)h * 128u + tid;
    float xv = x[idx];
    float ss = wave32_sum(xv * xv);
    if (lane == 0u) smem[wave] = ss;
    wg_sync();
    float tot = smem[0] + smem[1] + smem[2] + smem[3];
    float inv = fast_rsqrt(tot * (1.0f / 128.0f) + eps);
    float v = (xv * inv * w[tid]) * fast_silu(gate[idx]);
    float amax = wave32_max(v >= 0.0f ? v : -v);
    float sum = wave32_sum(v);
    float d = amax * (1.0f / 127.0f);
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint b = h * 4u + wave;
    yq[b].qs[lane] = q8_round(v * id);
    if (lane == 0u) { yq[b].d = d; yq[b].s = sum; }
}

// FUSED Gate + Up + SiLU + Q8_1 quantize in ONE launch (eliminates 19968-elem global write+read!)
// Each WG = 8 waves * 4 rows/wave = 32 rows = EXACTLY 1 block_q8_1! (n_ff % 32 == 0 for all models!)
// Launch: grid=(M / 32, 1, 1), block=(256, 1, 1)
__kernel void fused_gate_up_silu_q8_1(__global const uchar* __restrict W_gate,
                                      __global const uchar* __restrict W_up,
                                      __global const block_q8_1* __restrict xq,
                                      __global block_q8_1* __restrict yq,
                                      int M, int K) {
    __local float s_out[32];
    uint wave = lid_x() >> 5;
    uint lane = lid_x() & 31u;
    int wg = (int)wid_x();
    int row0 = wg * 32 + (int)wave * 4;
    int n_sb = K >> 8;
    size_t rb = (size_t)n_sb * 144u;
    uint lane_sb = lane >> 3;
    uint lane_q  = lane & 7u;
    uint c  = lane_q >> 1;
    uint hi = lane_q & 1u;

    __global const uchar* rg[4];
    __global const uchar* ru[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        size_t ro = (size_t)(row0 + j) * rb;
        rg[j] = W_gate + ro;
        ru[j] = W_up   + ro;
    }

    float ag[4] = {0, 0, 0, 0};
    float au[4] = {0, 0, 0, 0};
    for (int sb = (int)lane_sb; sb < n_sb; sb += 4) {
        __global const block_q8_1* xb0 = xq + (sb << 3) + (c << 1);
        __global const block_q8_1* xb1 = xb0 + 1;
        int4 x0 = *(__global const int4*)(xb0->qs + (hi << 4));
        int4 x1 = *(__global const int4*)(xb1->qs + (hi << 4));
        float xd0 = xb0->d, xd1 = xb1->d, xs0 = xb0->s, xs1 = xb1->s;
        size_t off = (size_t)sb * 144u;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            ag[j] += dot_q4k_preloaded(rg[j] + off, lane_q, x0, x1, xd0, xd1, xs0, xs1);
            au[j] += dot_q4k_preloaded(ru[j] + off, lane_q, x0, x1, xd0, xd1, xs0, xs1);
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        float sg = wave32_sum(ag[j]);
        float su = wave32_sum(au[j]);
        if (lane == 0u) s_out[wave * 4u + (uint)j] = fast_silu(sg) * su;
    }
    wg_sync();
    if (wave == 0u) {
        float v = s_out[lane];
        float amax = wave32_max(v >= 0.0f ? v : -v);
        float sum = wave32_sum(v);
        float d = amax * (1.0f / 127.0f);
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        yq[wg].qs[lane] = q8_round(v * id);
        if (lane == 0u) { yq[wg].d = d; yq[wg].s = sum; }
    }
}

// Also 2-row-per-wave Q8_1 variant (grid=(M / 32, 1, 1), block=(512, 1, 1) -> 16 waves * 2 rows = 32!)
__kernel __attribute__((amdgpu_flat_work_group_size(512, 512)))
void fused_gate_up_silu_q8_1_nr2(__global const uchar* __restrict W_gate,
                                          __global const uchar* __restrict W_up,
                                          __global const block_q8_1* __restrict xq,
                                          __global block_q8_1* __restrict yq,
                                          int M, int K) {
    __local float s_out[32];
    uint wave = lid_x() >> 5;
    uint lane = lid_x() & 31u;
    int wg = (int)wid_x();
    int row0 = wg * 32 + (int)wave * 2;
    int n_sb = K >> 8;
    size_t rb = (size_t)n_sb * 144u;
    uint lane_sb = lane >> 3;
    uint lane_q  = lane & 7u;
    uint c  = lane_q >> 1;
    uint hi = lane_q & 1u;

    __global const uchar* rg0 = W_gate + (size_t)row0 * rb;
    __global const uchar* rg1 = rg0 + rb;
    __global const uchar* ru0 = W_up + (size_t)row0 * rb;
    __global const uchar* ru1 = ru0 + rb;

    float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
    for (int sb = (int)lane_sb; sb < n_sb; sb += 4) {
        __global const block_q8_1* xb0 = xq + (sb << 3) + (c << 1);
        __global const block_q8_1* xb1 = xb0 + 1;
        int4 x0 = *(__global const int4*)(xb0->qs + (hi << 4));
        int4 x1 = *(__global const int4*)(xb1->qs + (hi << 4));
        float xd0 = xb0->d, xd1 = xb1->d, xs0 = xb0->s, xs1 = xb1->s;
        size_t off = (size_t)sb * 144u;
        ag0 += dot_q4k_preloaded(rg0 + off, lane_q, x0, x1, xd0, xd1, xs0, xs1);
        au0 += dot_q4k_preloaded(ru0 + off, lane_q, x0, x1, xd0, xd1, xs0, xs1);
        ag1 += dot_q4k_preloaded(rg1 + off, lane_q, x0, x1, xd0, xd1, xs0, xs1);
        au1 += dot_q4k_preloaded(ru1 + off, lane_q, x0, x1, xd0, xd1, xs0, xs1);
    }
    ag0 = wave32_sum(ag0); au0 = wave32_sum(au0);
    ag1 = wave32_sum(ag1); au1 = wave32_sum(au1);
    if (lane == 0u) {
        s_out[wave * 2u]      = fast_silu(ag0) * au0;
        s_out[wave * 2u + 1u] = fast_silu(ag1) * au1;
    }
    wg_sync();
    if (wave == 0u) {
        float v = s_out[lane];
        float amax = wave32_max(v >= 0.0f ? v : -v);
        float sum = wave32_sum(v);
        float d = amax * (1.0f / 127.0f);
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        yq[wg].qs[lane] = q8_round(v * id);
        if (lane == 0u) { yq[wg].d = d; yq[wg].s = sum; }
    }
}

// 4-waves-per-row Q4_K GEMV (128 threads = 16 superblocks/step for ultra-high GDDR6 latency hiding on tall K!)
// Launch: grid=((M + 1) / 2, 1, 1), block=(256, 1, 1) (2 rows/WG, 4 waves/row)
__kernel void gemv_q4k_u4_4wpr(__global const uchar* __restrict W,
                               __global const block_q8_1* __restrict xq,
                               __global const float* __restrict bias,
                               __global float* __restrict y,
                               int M, int K, int has_bias) {
    __local float smem[8];
    uint wave = lid_x() >> 5;   // 0..7
    uint lane = lid_x() & 31u;
    uint r_local = wave >> 2;   // 0 or 1
    uint r_q     = wave & 3u;   // 0..3
    int row = (int)(wid_x() * 2u + r_local);
    if (row >= M) return;

    int n_sb = K >> 8;
    __global const uchar* r = W + (size_t)row * (size_t)n_sb * 144u;
    uint sb_idx = r_q * 4u + (lane >> 3); // 0..15
    uint lane_q = lane & 7u;

    float acc = 0.0f;
    for (int sb = (int)sb_idx; sb < n_sb; sb += 16) {
        acc += dot_q4k_q8_1_lane16(r + (size_t)sb * 144u, xq + (sb << 3), lane_q);
    }
    acc = wave32_sum(acc);
    if (lane == 0u) smem[wave] = acc;
    wg_sync();
    if (r_q == 0u && lane == 0u) {
        uint b = r_local * 4u;
        float tot = smem[b] + smem[b + 1u] + smem[b + 2u] + smem[b + 3u];
        y[row] = has_bias ? (tot + bias[row]) : tot;
    }
}

// Fast 2-waves-per-row FUSED Q+K+V+gate (Muse-Glimmer: 8704 rows x 6656!)
// Launch: grid=((q_dim + 2*kv_dim + gate_dim + 3) / 4, 1, 1), block=(256, 1, 1)
__kernel void fused_qkvg_u4_2wpr(__global const uchar* __restrict Wq,
                                 __global const uchar* __restrict Wk,
                                 __global const uchar* __restrict Wv,
                                 __global const uchar* __restrict Wg,
                                 __global const block_q8_1* __restrict xq,
                                 __global float* __restrict q_out,
                                 __global float* __restrict k_out,
                                 __global float* __restrict v_out,
                                 __global float* __restrict g_out,
                                 int q_dim, int kv_dim, int gate_dim, int K,
                                 int wk_type, int wv_type) {
    __local float smem[8];
    uint wave = lid_x() >> 5;
    uint lane = lid_x() & 31u;
    uint r_local = wave >> 1;
    uint r_half  = wave & 1u;
    int g_row = (int)(wid_x() * 4u + r_local);
    int total = q_dim + 2 * kv_dim + gate_dim;
    if (g_row >= total) return;

    int n_sb = K >> 8;
    int ttype;
    __global const uchar* row_ptr;
    __global float* out_ptr;

    if (g_row < q_dim) {
        ttype = 12;
        row_ptr = Wq + (size_t)g_row * (size_t)n_sb * 144u;
        out_ptr = q_out + g_row;
    } else if (g_row < q_dim + kv_dim) {
        int r = g_row - q_dim;
        ttype = wk_type;
        size_t rb = (ttype == 12) ? ((size_t)n_sb * 144u) : ((ttype == 14) ? ((size_t)n_sb * 210u) : ((size_t)(K >> 5) * 34u));
        row_ptr = Wk + (size_t)r * rb;
        out_ptr = k_out + r;
    } else if (g_row < q_dim + 2 * kv_dim) {
        int r = g_row - q_dim - kv_dim;
        ttype = wv_type;
        size_t rb = (ttype == 12) ? ((size_t)n_sb * 144u) : ((ttype == 14) ? ((size_t)n_sb * 210u) : ((size_t)(K >> 5) * 34u));
        row_ptr = Wv + (size_t)r * rb;
        out_ptr = v_out + r;
    } else {
        int r = g_row - q_dim - 2 * kv_dim;
        ttype = 12;
        row_ptr = Wg + (size_t)r * (size_t)n_sb * 144u;
        out_ptr = g_out + r;
    }

    float acc = 0.0f;
    if (ttype == 12) {
        uint sb_idx = r_half * 4u + (lane >> 3);
        uint lane_q = lane & 7u;
        for (int sb = (int)sb_idx; sb < n_sb; sb += 8) {
            acc += dot_q4k_q8_1_lane16(row_ptr + (size_t)sb * 144u, xq + (sb << 3), lane_q);
        }
    } else if (ttype == 14) {
        uint sb_idx = r_half * 2u + (lane >> 4);
        uint lane_k = lane & 15u;
        for (int sb = (int)sb_idx; sb < n_sb; sb += 4) {
            acc += dot_q6k_q8_1_lane16(row_ptr + (size_t)sb * 210u, xq + (sb << 3), lane_k);
        }
    } else {
        int n_blk = K >> 5;
        uint b_idx = r_half * 4u + (lane >> 3);
        uint lane_q = lane & 7u;
        for (int b = (int)b_idx; b < n_blk; b += 8) {
            __global const uchar* blk = row_ptr + (size_t)b * 34u;
            float dw = f16_to_f32(load_u16_a2(blk));
            int q4 = (int)load_u32_from_u16(blk + 2u + (lane_q << 2));
            __global const block_q8_1* xb = xq + b;
            int x4 = *(__global const int*)(xb->qs + (lane_q << 2));
            acc += dw * xb->d * (float)dot4_ii(q4, x4, 0);
        }
    }
    acc = wave32_sum(acc);
    if (lane == 0u) smem[wave] = acc;
    wg_sync();
    if (r_half == 0u && lane == 0u) *out_ptr = smem[r_local * 2u] + smem[r_local * 2u + 1u];
}

// Fast 1-row-per-wave Fused Gate+Up+SiLU+Q8_1 variant (grid=(M / 32, 1, 1), block=(1024, 1, 1) -> 32 waves!)
__kernel __attribute__((amdgpu_flat_work_group_size(1024, 1024)))
void fused_gate_up_silu_q8_1_nr1(__global const uchar* __restrict W_gate,
                                          __global const uchar* __restrict W_up,
                                          __global const block_q8_1* __restrict xq,
                                          __global block_q8_1* __restrict yq,
                                          int M, int K) {
    __local float s_out[32];
    uint wave = lid_x() >> 5;
    uint lane = lid_x() & 31u;
    int wg = (int)wid_x();
    int row = wg * 32 + (int)wave;
    int n_sb = K >> 8;
    size_t ro = (size_t)row * (size_t)n_sb * 144u;
    __global const uchar* rg = W_gate + ro;
    __global const uchar* ru = W_up   + ro;
    uint lane_sb = lane >> 3;
    uint lane_q  = lane & 7u;
    uint c  = lane_q >> 1;
    uint hi = lane_q & 1u;

    float ag = 0.0f, au = 0.0f;
    for (int sb = (int)lane_sb; sb < n_sb; sb += 4) {
        __global const block_q8_1* xb0 = xq + (sb << 3) + (c << 1);
        __global const block_q8_1* xb1 = xb0 + 1;
        int4 x0 = *(__global const int4*)(xb0->qs + (hi << 4));
        int4 x1 = *(__global const int4*)(xb1->qs + (hi << 4));
        float xd0 = xb0->d, xd1 = xb1->d, xs0 = xb0->s, xs1 = xb1->s;
        size_t off = (size_t)sb * 144u;
        ag += dot_q4k_preloaded(rg + off, lane_q, x0, x1, xd0, xd1, xs0, xs1);
        au += dot_q4k_preloaded(ru + off, lane_q, x0, x1, xd0, xd1, xs0, xs1);
    }
    ag = wave32_sum(ag);
    au = wave32_sum(au);
    if (lane == 0u) s_out[wave] = fast_silu(ag) * au;
    wg_sync();
    if (wave == 0u) {
        float v = s_out[lane];
        float amax = wave32_max(v >= 0.0f ? v : -v);
        float sum = wave32_sum(v);
        float d = amax * (1.0f / 127.0f);
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        yq[wg].qs[lane] = q8_round(v * id);
        if (lane == 0u) { yq[wg].d = d; yq[wg].s = sum; }
    }
}
'''

KERNEL_NAMES = [
    "quantize_q8_1",
    "rmsnorm_f32",
    "rmsnorm_q8_1",
    "add_rmsnorm_q8_1",
    "rmsnorm_batch",
    "gemv_q4k_u4_nr1",
    "gemv_q4k_u4_nr2",
    "gemv_q4k_u4_nr4",
    "gemv_q4k_u4_2wpr",
    "fused_gate_up_silu_u4",
    "fused_qkv_u4",
    "gemv_q6k_sd4_nr1",
    "gemv_q6k_sd4_nr2",
    "embed_q6k_dyn",
    "rope_kv_store_f16_dyn",
    "gqa_attn_decode_f16_dyn",
    "gqa_attn_decode_128_f16_dyn",
    "argmax_f32",
    "temperature_candidates",
    "muse_scores",
    "muse_values",
    "embed_q6k_batch",
    "gemm_q4k_q8_1_b8",
    "gemm_q6k_q8_1_b8",
    "quantize_q8_1_batch",
    "rope_kv_store_f16_batch",
    "gqa_attn_prefill_f16",
    "silu_mul_f32",
    "vec_add_f32",
    "bw_read_u4",
    # Magma v4: Q8_0 + Q4_K embed
    "gemv_q8_0_sd4_nr1",
    "gemv_q8_0_sd4_nr2",
    "gemm_q8_0_q8_1_b8",
    "embed_q8_0_dyn",
    "embed_q8_0_batch",
    "embed_q4k_dyn",
    "embed_q4k_batch",
    # Magma v4: FP16 dequant & bridge for rocblas_hgemm WMMA
    "dequant_q4k_to_f16",
    "dequant_q6k_to_f16",
    "dequant_q8_0_to_f16",
    "f32_to_f16_vec",
    "f16_to_f32_vec",
    "f16_to_f32_bias",
    "f16_to_f32_add",
    "f16_silu_mul_f32",
    "f16_gate_sigmoid_mul_f32",
    # Magma v4: Muse-Glimmer ops
    "rmsnorm_unit_batch",
    "rmsnorm_heads_f32",
    "mul_sigmoid_f32",
    "post_norm_add_f32",
    "softcap_scale_logits",
    # Magma v4: Qwen3.8 (qwen35) ops
    "split_q_gate_f32",
    "rope_kv_store_partial_f16_dyn",
    "rope_kv_store_partial_f16_batch",
    "ssm_conv1d_silu_step",
    "ssm_conv1d_silu_batch",
    "ssm_gate_beta_f32",
    "gated_delta_net_batch",
    "rmsnorm_gated_silu_f32",
    # Magma v5 ultra-fused decode kernels
    "rmsnorm_q8_1_fast",
    "add_rmsnorm_q8_1_fast",
    "post_norm_add_rmsnorm_q8_1",
    "fused_qkvg_u4",
    "fused_deltanet_proj_u4",
    "qknorm_rope_kv_store_f16_dyn",
    "mul_sigmoid_quantize_q8_1",
    "rmsnorm_gated_silu_q8_1",
    "fused_gate_up_silu_q8_1",
    "fused_gate_up_silu_q8_1_nr2",
    "fused_gate_up_silu_q8_1_nr1",
    "gemv_q4k_u4_4wpr",
    "fused_qkvg_u4_2wpr",
]
