// Phase 3 codegen probe (2026-12-13): generic SKINNY's o-projection pipeline, hand-ported to MSL, to price how much of
// the GEMV gap is Slang's code generation. gemm_q4k_o_hand.metal carries the shipped kernels' two pragmas;
// gemm_q4k_o_hand_nopragmas.metal is the same file without those two lines (the probe checks that).
//
// Ported: gemm_q_skinny_h (gemm_q_skinny_body.slang, gemm_q_common.slang, quant_read.slang) as QuantizedGemm runs it for
// the o projection: Q4_K (QFORMAT 3, QBLOCK 256), m = 1 (QROWS 1, tree variant ""), the paired mapping (QTPC 32),
// FP16 in and out, alpha = 1, beta = 0, no epilogue.
//
// Kept exactly, so the output is byte-identical (contract v2 C2.1):
//  - each unit's s = sum a q (one fma chain per row, in order of k) and sumA (one add chain, in order of k), both
//    starting from 0.0f as SKINNY's do;
//  - the unit's term fl(fl(D s) - fl(M sumA)) (blockTerm), D and M decoded as kScale does (both exact in FP32);
//  - the mapping: 256-thread groups, 32 threads per column set, 2 columns per thread (16 columns per group); thread
//    t < 16 adds its own unit b0 + t, then thread t + 16's unit b0 + t + 16, taken by simd_shuffle;
//  - the tree over the 16 accumulators in threadgroup memory (red[2][256]) at strides 8, 4, 2, 1, with SKINNY's six
//    barriers (four in the tree, one before the store, and the trailing one of its rows loop);
//  - the store: alpha * acc, rounded once to the output type.
// Changed (code generation only):
//  - 16-byte loads: one uint4 of codes per row per unit, one uint4 super-block record (d, dmin and the 12 scale bytes)
//    per row per unit, four uint4 of activations per unit; SKINNY issues 4 code words + 4 scale words per row and
//    16 activation words per unit, all scalar 32-bit loads;
//  - inputs `device const`, the parameters a `constant` reference; no pointer-context struct;
//  - the 32 elements of a unit straight-line: no c8 loop, no rows loop, no format switches, no epilogue switch;
//  - no bounds or validity checks (col0 < n, the row and unit clamps, `valid`): at the o shape they are always true.
// The shape stays a run-time parameter (n, k and the parameter offset in HandParams), as in SKINNY and llama.cpp.
// Preconditions: n % 16 == 0, k % 1024 == 0 (units a multiple of 32), A, W and C on 16 bytes, C holds n outputs.
//
// Bindings: A (FP16, k) at 0, W (a packed Q4_K QuantizedMatrix, n x k) at 1, C (n) at 2, HandParams at 3.
// Options by #define, which the probe prepends:
//  - HAND_FIXED_SHAPE: k = n = 4096 and the parameter offset compiled in, the step loop fully unrolled (prices shape
//    specialization on top of code generation, as the fixed kv/down/fused kernels have it);
//  - HAND_OUT_F32: FP32 C, for the strong equality check against SKINNY's FP32-output pipeline.
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
#include <metal_stdlib>
using namespace metal;

struct HandParams
{
    uint n;        // outputs: the rows of W
    uint k;        // inputs: the columns of W
    uint qparams;  // the first word of the block parameters in W: QuantizedMatrix.parameterOffset() / 4
    float alpha;
};

#ifdef HAND_OUT_F32
typedef float out_t;
#else
typedef half out_t;
#endif

#ifdef HAND_FIXED_SHAPE
#define SHAPE_K 4096u
#define SHAPE_QPARAMS (4096u * 4096u / 8u)
#define STEP_LOOP _Pragma("clang loop unroll(full)") for
#else
#define SHAPE_K (p.k)
#define SHAPE_QPARAMS (p.qparams)
#define STEP_LOOP for
#endif

#define THREADS 256u   // SKINNY's group
#define TPC 32u        // threads per column set: the paired mapping
#define CPT 2u         // columns per thread

// Two elements of the unit (one FP16 pair), in order of k: sumA's add, then each row's fma (SKINNY's t loop: load8A's
// aLo/aHi, load8Codes's nibbles)
static inline void pair2(uint xw, uint c0, uint c1, uint shift, thread float &s0, thread float &s1, thread float &sumA)
{
    const float2 a = float2(as_type<half2>(xw));
    sumA = sumA + a.x;
    s0 = fma(a.x, float((c0 >> shift) & 15u), s0);
    s1 = fma(a.x, float((c1 >> shift) & 15u), s1);
    sumA = sumA + a.y;
    s0 = fma(a.y, float((c0 >> (shift + 4u)) & 15u), s0);
    s1 = fma(a.y, float((c1 >> (shift + 4u)) & 15u), s1);
}

// Eight elements: one uint4 of activations against one code word of each row (one c8 sub-step of SKINNY)
static inline void run8(uint4 x, uint c0, uint c1, thread float &s0, thread float &s1, thread float &sumA)
{
    pair2(x.x, c0, c1, 0u, s0, s1, sumA);
    pair2(x.y, c0, c1, 8u, s0, s1, sumA);
    pair2(x.z, c0, c1, 16u, s0, s1, sumA);
    pair2(x.w, c0, c1, 24u, s0, s1, sumA);
}

// (D, M) of sub-block j of a Q4_K super-block record (x: d | dmin << 16; y, z, w: the 12 scale bytes): kScale's
// decode (llama.cpp's get_scale_min_k4). Both products are exact in FP32 (11-bit d times a 6-bit integer).
static inline float2 unitScale(uint4 rec, uint j)
{
    const uint shift = 8u * (j & 3u);
    const uint a = rec.y >> shift, b = rec.z >> shift, c = rec.w >> shift;
    const bool low = j < 4u;
    const uint sc = low ? a & 63u : (c & 15u) | (((a >> 6) & 3u) << 4);
    const uint mn = low ? b & 63u : ((c >> 4) & 15u) | (((b >> 6) & 3u) << 4);
    const float2 dm = float2(as_type<half2>(rec.x));
    return float2(dm.x * float(sc), dm.y * float(mn));
}

kernel void gemm_q4k_o_hand(device const uint4 *a4 [[buffer(0)]],
                            device const uint4 *w4 [[buffer(1)]],
                            device out_t *c [[buffer(2)]],
                            constant HandParams &p [[buffer(3)]],
                            uint3 gpos [[threadgroup_position_in_grid]],
                            uint3 tpos [[thread_position_in_threadgroup]])
{
    threadgroup float red[CPT][THREADS];
    const uint lid = tpos.x, lane = lid % TPC;
    const uint col0 = gpos.x * (THREADS / TPC * CPT) + lid / TPC * CPT;
    const uint units = SHAPE_K / 32u;   // 32-element units per row (Q4_K sub-blocks)
    // rows col0 and col0 + 1: their codes (16 bytes per unit) and super-block records (16 bytes per 8 units)
    device const uint4 *codes0 = w4 + col0 * units;
    device const uint4 *codes1 = codes0 + units;
    device const uint4 *rec0 = w4 + (SHAPE_QPARAMS >> 2) + col0 * (units / 8u);
    device const uint4 *rec1 = rec0 + units / 8u;
    // accumulator `lane` of each column (threads lane < 16)
    float acc0 = 0.0f, acc1 = 0.0f;
    STEP_LOOP (uint b0 = 0u; b0 < units; b0 += TPC)
    {
        const uint bl = b0 + lane;   // this thread's unit
        const uint4 q0 = codes0[bl], q1 = codes1[bl];
        const uint4 r0 = rec0[bl / 8u], r1 = rec1[bl / 8u];
        device const uint4 *x = a4 + 4u * bl;
        const uint4 x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
        const float2 sc0 = unitScale(r0, bl % 8u), sc1 = unitScale(r1, bl % 8u);
        float s0 = 0.0f, s1 = 0.0f, sumA = 0.0f;
        run8(x0, q0.x, q1.x, s0, s1, sumA);
        run8(x1, q0.y, q1.y, s0, s1, sumA);
        run8(x2, q0.z, q1.z, s0, s1, sumA);
        run8(x3, q0.w, q1.w, s0, s1, sumA);
        // the unit's terms: blockTerm's two products, each rounded, then the subtraction
        float t0 = sc0.x * s0;
        t0 = t0 - sc0.y * sumA;
        float t1 = sc1.x * s1;
        t1 = t1 - sc1.y * sumA;
        const ushort partner = ushort((lane + 16u) & 31u);
        const float o0 = simd_shuffle(t0, partner), o1 = simd_shuffle(t1, partner);
        if (lane < 16u)
        {
            acc0 = acc0 + t0;
            acc0 = acc0 + o0;
            acc1 = acc1 + t1;
            acc1 = acc1 + o1;
        }
    }
    // the fixed tree over the 16 accumulators (threads lane < 16 of each column set)
    red[0][lid] = acc0;
    red[1][lid] = acc1;
    for (uint w = 8u; w > 0u; w /= 2u)
    {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < w)
        {
            red[0][lid] = red[0][lid] + red[0][lid + w];
            red[1][lid] = red[1][lid] + red[1][lid + w];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u)
    {
        c[col0] = out_t(p.alpha * red[0][lid]);
        c[col0 + 1u] = out_t(p.alpha * red[1][lid]);
    }
    // SKINNY's rows loop ends every row with this barrier; kept so both kernels synchronize the same way
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
