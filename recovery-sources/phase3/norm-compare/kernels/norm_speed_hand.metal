// Phase 3 norm-compare (2026-12-13): hand-written MSL prototypes of DMK's RMS norm as the engine runs it (Norms,
// norm_f16_h: FP16 x in, FP16 y out, FP32 weight; m = 1), for NormSpeedProbe. Each prototype must give the SAME BITS as
// norm_f16_h in the same mode; NormSpeedProbe#check proves it before anything is timed. Only the code differs.
//
// norm_f16_h's arithmetic, kept exactly (norm_body.slang; shipped MSL norm_f16_h.metal):
//  - partial c (c = 0..255) = (((0 + fl(x[c] x[c])) + fl(x[c+256] x[c+256])) + ...), j = c, c + 256, ... < n, in order,
//    each product rounded, then each add rounded (contract off);
//  - the fixed tree (the kit's DG_GROUP_REDUCE over 256): level k = 128, 64, 32, 16, 8, 4, 2, 1: p[c] = p[c] + p[c + k]
//    for c < k; the sum is p[0];
//  - mean = sum / float(n) (default) or sum * invN (fast exact: the host's fl(1/n)); r = rsqrt(mean + eps) (default:
//    the device's rsqrt under DynamisGPU's compile options) or fixedRsqrt(mean + eps) (fast exact);
//  - y[j] = half(fl(fl(x[j] r) w[j])), round to nearest even.
// Floating-point addition is commutative bit for bit, so only which values pair at each level matters, not which
// thread adds them or in which operand order.
//
// Entry points. Bindings: x (FP16, n) at 0, w (FP32, n) at 1, y (FP16, n) at 2, NormSpeedParams at 3. One group, m = 1.
//  - ns_tree1   (256 threads): norm_f16_h's loops unchanged; only the tree changes: 1 barrier instead of 11
//               (nsTreeSum256). Prices the tree alone.
//  - ns_fast256 (256 threads): the same thread-to-partial mapping; every x and w load of a thread issued before the
//               first use and kept in registers (n <= 4096); the tree as ns_tree1.
//  - ns_simd32  (32 threads, one simdgroup): lane q owns partials 8q .. 8q+7 (two half4 loads per 256-element step);
//               the tree without a barrier or threadgroup memory (n % 256 == 0, n <= 4096).
//  - ns_copy    (256 threads): y = x with norm_f16_h's loop shape: a dispatch-plus-one-memory-pass floor.
//  - ns_empty   (256 threads): nothing: the dispatch floor.
// Option by #define, which the probe prepends: NS_REPRODUCIBLE (fast exact mode's mean and fixedRsqrt).
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
#include <metal_stdlib>
using namespace metal;

struct NormSpeedParams
{
    uint n;
    float eps;
    float invN;   // fl(1 / n), from the host, as Norms passes it
    uint pad;
};

#define NS_KMAX 16u   // ns_fast256, ns_simd32: at most 16 elements per partial (n <= 4096)

#ifdef NS_REPRODUCIBLE
// norm_body.slang's fixedRsqrt, operation for operation as norm_f16_h.metal has it
static inline float nsFixedRsqrt(float x)
{
    if (!(x > 0.0f)) return x == 0.0f ? as_type<float>(0x7F800000u) : as_type<float>(0x7FC00000u);
    if (x == as_type<float>(0x7F800000u)) return 0.0f;
    float s = x, scale = 1.0f;
    if (x < as_type<float>(0x00800000u)) { s = x * 16777216.0f; scale = 4096.0f; }
    float y = as_type<float>(0x5F375A86u - (as_type<uint>(s) >> 1));
    const float nh = -(0.5f * s);
    y = y * fma(nh, y * y, 1.5f);
    y = y * fma(nh, y * y, 1.5f);
    y = y * fma(nh, y * y, 1.5f);
    return y * scale;
}
static inline float nsMean(float s, constant NormSpeedParams &p) { return s * p.invN; }
static inline float nsRsqrt(float v) { return nsFixedRsqrt(v); }
#else
static inline float nsMean(float s, constant NormSpeedParams &p) { return s / float(p.n); }
static inline float nsRsqrt(float v) { return rsqrt(v); }
#endif

// norm_f16_h's tree over the 256 partials, the same pairing at every level, in one barrier (DG_GROUP_REDUCE plus
// DG_GROUP_BROADCAST and groupSum's trailing barrier take 11). Thread t = 32 s + l holds partial t.
//  - Levels 128, 64 and 32 pair lane l of simdgroups (s, s+4), then (s, s+2), then (0, 1): the cross-simdgroup levels.
//    Every simdgroup redoes them for its own lane l from the 8 stored partials l, l+32, ..., l+224 (r0 .. r7).
//  - Levels 16, 8, 4, 2, 1 pair lanes l and l+k inside simdgroup 0. simd_shuffle_xor(k) gives lane l the partner l ^ k,
//    which is l + k for l < k; since a + b == b + a bit for bit, lanes l and l ^ k hold the same bits after each level,
//    so every lane ends with lane 0's bits and no broadcast is needed.
// red is written once per dispatch, so no trailing barrier is needed either.
static inline float nsTreeSum256(threadgroup float *red, uint t, uint l, float partial)
{
    red[t] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float r0 = red[l],       r1 = red[l + 32u],  r2 = red[l + 64u],  r3 = red[l + 96u];
    const float r4 = red[l + 128u], r5 = red[l + 160u], r6 = red[l + 192u], r7 = red[l + 224u];
    const float a0 = r0 + r4, a1 = r1 + r5, a2 = r2 + r6, a3 = r3 + r7;   // level 128: t + 128 (t = l + 32i, i < 4)
    const float b0 = a0 + a2, b1 = a1 + a3;                                // level 64:  t + 64  (i < 2)
    float c = b0 + b1;                                                     // level 32:  t + 32  (i = 0)
    c = c + simd_shuffle_xor(c, ushort(16));                               // level 16:  lane l + 16
    c = c + simd_shuffle_xor(c, ushort(8));                                // level 8
    c = c + simd_shuffle_xor(c, ushort(4));                                // level 4
    c = c + simd_shuffle_xor(c, ushort(2));                                // level 2
    c = c + simd_shuffle_xor(c, ushort(1));                                // level 1
    return c;
}

kernel void ns_tree1(device const half *x [[buffer(0)]],
                     device const float *w [[buffer(1)]],
                     device half *y [[buffer(2)]],
                     constant NormSpeedParams &p [[buffer(3)]],
                     uint t [[thread_position_in_threadgroup]],
                     uint l [[thread_index_in_simdgroup]])
{
    threadgroup float red[256];
    const uint n = p.n;
    float partial = 0.0f;
    for (uint j = t; j < n; j += 256u)
    {
        const float v = float(x[j]);
        partial = partial + v * v;
    }
    const float inv = nsRsqrt(nsMean(nsTreeSum256(red, t, l, partial), p) + p.eps);
    for (uint j = t; j < n; j += 256u) y[j] = half(float(x[j]) * inv * w[j]);
}

kernel void ns_fast256(device const half *x [[buffer(0)]],
                       device const float *w [[buffer(1)]],
                       device half *y [[buffer(2)]],
                       constant NormSpeedParams &p [[buffer(3)]],
                       uint t [[thread_position_in_threadgroup]],
                       uint l [[thread_index_in_simdgroup]])
{
    threadgroup float red[256];
    const uint n = p.n;
    half v[NS_KMAX];
    float wv[NS_KMAX];
    // every load first: a thread's 16 x and 16 w loads are in flight before the first use
    for (uint k = 0; k < NS_KMAX; k++) { const uint j = t + 256u * k; v[k] = j < n ? x[j] : half(0.0h); }
    for (uint k = 0; k < NS_KMAX; k++) { const uint j = t + 256u * k; wv[k] = j < n ? w[j] : 0.0f; }
    float partial = 0.0f;
    for (uint k = 0; k < NS_KMAX; k++)
    {
        if (t + 256u * k < n)
        {
            const float f = float(v[k]);
            partial = partial + f * f;
        }
    }
    const float inv = nsRsqrt(nsMean(nsTreeSum256(red, t, l, partial), p) + p.eps);
    for (uint k = 0; k < NS_KMAX; k++)
    {
        const uint j = t + 256u * k;
        if (j < n) y[j] = half(float(v[k]) * inv * wv[k]);
    }
}

// Lane q owns partials c = 8q + r (r = 0..7): element 256k + 8q + r is component r of half4 64k + 2q (r < 4) or
// component r - 4 of half4 64k + 2q + 1. The tree:
//  - levels 128, 64, 32, 16, 8 pair partial 8q + r with 8(q + m) + r, m = 16, 8, 4, 2, 1: lane q ^ m, the same r
//    (simd_shuffle_xor on both float4 accumulators; every lane ends with lane 0's bits, as in nsTreeSum256);
//  - levels 4, 2, 1 pair r with r + 4, r + 2, r + 1 inside the lane.
kernel void ns_simd32(device const half4 *x4 [[buffer(0)]],
                      device const float4 *w4 [[buffer(1)]],
                      device half4 *y4 [[buffer(2)]],
                      constant NormSpeedParams &p [[buffer(3)]],
                      uint q [[thread_index_in_simdgroup]])
{
    const uint kc = p.n / 256u;   // n % 256 == 0 and n <= 4096 (the probe's shape)
    half4 lo[NS_KMAX], hi[NS_KMAX];
    for (uint k = 0; k < NS_KMAX; k++)
    {
        lo[k] = k < kc ? x4[64u * k + 2u * q] : half4(0.0h);
        hi[k] = k < kc ? x4[64u * k + 2u * q + 1u] : half4(0.0h);
    }
    float4 al = float4(0.0f), ah = float4(0.0f);
    for (uint k = 0; k < NS_KMAX; k++)
    {
        if (k < kc)
        {
            const float4 fl = float4(lo[k]), fh = float4(hi[k]);
            al = al + fl * fl;
            ah = ah + fh * fh;
        }
    }
    for (ushort m = 16; m >= 1; m >>= 1)
    {
        al = al + simd_shuffle_xor(al, m);
        ah = ah + simd_shuffle_xor(ah, m);
    }
    const float4 d = al + ah;                       // level 4: (0,4) (1,5) (2,6) (3,7)
    const float e0 = d.x + d.z, e1 = d.y + d.w;     // level 2: (0,2) (1,3)
    const float s = e0 + e1;                        // level 1
    const float inv = nsRsqrt(nsMean(s, p) + p.eps);
    for (uint k = 0; k < NS_KMAX; k++)
    {
        if (k < kc)
        {
            const uint i = 64u * k + 2u * q;
            y4[i] = half4(float4(lo[k]) * inv * w4[i]);
            y4[i + 1u] = half4(float4(hi[k]) * inv * w4[i + 1u]);
        }
    }
}

kernel void ns_copy(device const half *x [[buffer(0)]],
                    device const float *w [[buffer(1)]],
                    device half *y [[buffer(2)]],
                    constant NormSpeedParams &p [[buffer(3)]],
                    uint t [[thread_position_in_threadgroup]])
{
    if (p.n == 0u) { y[0] = half(w[0]); return; }   // never taken: keeps every binding referenced
    for (uint j = t; j < p.n; j += 256u) y[j] = x[j];
}

kernel void ns_empty(device const half *x [[buffer(0)]],
                     device const float *w [[buffer(1)]],
                     device half *y [[buffer(2)]],
                     constant NormSpeedParams &p [[buffer(3)]])
{
    if (p.n == 0u) y[0] = x[0] + half(w[0]);   // never taken: keeps every binding referenced; otherwise nothing
}
