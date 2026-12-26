// Phase 3, 2026-12-14 (the maintainer's morning notes, items 1 and 3b). One Metal harness, two measurements:
//
//  bw    GPU read bandwidth variants for the floor check (item 3b): does the MLX 4 GiB sum (498.7 GB/s) understate peak?
//        uint4 loads, 1 or 4 loads in flight per thread, grid-stride or block-contiguous, one or two buffers, float4 sum
//        (MLX-like), several grid sizes; 4 GiB in one buffer, and 128 MiB reads (one 32K layer's KV) cycled over 32
//        distinct buffers (4 GiB, cold). GPU time from command-buffer timestamps.
//  step  The price of a dispatch transition (item 1), unprofiled, no trace: a synthetic decode step with our dispatch
//        list (389 dispatches per token: the fused arm's counts, each dispatch reading its kernel's bytes from a cold
//        6 GiB pool with its kernel's threadgroup count), encoded four ways and interleaved per round:
//          S   serial encoder (today's DynamisGPU);
//          S2  serial, alternating between two identical pipelines (pipeline switch on every dispatch);
//          B   concurrent encoder, a buffer barrier before every dispatch (the prototype's first arm);
//          D   concurrent encoder, barriers only where the decode chain depends (~10 per layer; the tracked arm's shape);
//          M   the same bytes in 33 dispatches (one per layer, plus the head): the work without the transitions.
//        S - M over the removed dispatches is the serial transition price; B - M the barrier price.
//        A tiny-only list (389 one-threadgroup dispatches) prices launch plus drain without work.
//
// Build: clang -fobjc-arc -O2 -framework Metal -framework Foundation dispatchbw.m -o dispatchbw
// Usage: dispatchbw bw|step|all [rounds]   (run under the GPU lock, display off, runner services stopped)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *SRC =
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"struct P { uint n; uint base; uint chunk; uint pad; };\n"
"#define SINK(acc, out, idx) { uint v_ = acc.x ^ acc.y ^ acc.z ^ acc.w; if (v_ == 0x9e3779b9u) out[idx] = v_; }\n"
"kernel void read_gs1(device const uint4 *a [[buffer(0)]], device uint *out [[buffer(1)]], constant P &p [[buffer(2)]],\n"
"    uint tid [[thread_position_in_grid]], uint n [[threads_per_grid]]) {\n"
"  uint4 acc = 0; uint e = p.base + p.n;\n"
"  for (uint i = p.base + tid; i < e; i += n) acc ^= a[i];\n"
"  SINK(acc, out, 0) }\n"
"kernel void read_gs4(device const uint4 *a [[buffer(0)]], device uint *out [[buffer(1)]], constant P &p [[buffer(2)]],\n"
"    uint tid [[thread_position_in_grid]], uint n [[threads_per_grid]]) {\n"
"  uint4 a0 = 0, a1 = 0, a2 = 0, a3 = 0; uint e = p.base + p.n; uint i = p.base + tid;\n"
"  for (; i + 3 * n < e; i += 4 * n) { a0 ^= a[i]; a1 ^= a[i + n]; a2 ^= a[i + 2 * n]; a3 ^= a[i + 3 * n]; }\n"
"  for (; i < e; i += n) a0 ^= a[i];\n"
"  uint4 acc = a0 ^ a1 ^ a2 ^ a3; SINK(acc, out, 0) }\n"
"kernel void read_blk4(device const uint4 *a [[buffer(0)]], device uint *out [[buffer(1)]], constant P &p [[buffer(2)]],\n"
"    uint g [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]], uint t [[threads_per_threadgroup]]) {\n"
"  uint s = p.base + g * p.chunk; uint e = min(s + p.chunk, p.base + p.n);\n"
"  uint4 a0 = 0, a1 = 0, a2 = 0, a3 = 0; uint i = s + lid;\n"
"  for (; i + 3 * t < e; i += 4 * t) { a0 ^= a[i]; a1 ^= a[i + t]; a2 ^= a[i + 2 * t]; a3 ^= a[i + 3 * t]; }\n"
"  for (; i < e; i += t) a0 ^= a[i];\n"
"  uint4 acc = a0 ^ a1 ^ a2 ^ a3; SINK(acc, out, g) }\n"
"kernel void read_blk4b(device const uint4 *a [[buffer(0)]], device uint *out [[buffer(1)]], constant P &p [[buffer(2)]],\n"
"    uint g [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]], uint t [[threads_per_threadgroup]]) {\n"
"  uint s = p.base + g * p.chunk; uint e = min(s + p.chunk, p.base + p.n);\n"
"  uint4 a0 = 0, a1 = 0, a2 = 0, a3 = 0; uint i = s + lid;\n"
"  for (; i + 3 * t < e; i += 4 * t) { a0 ^= a[i]; a1 ^= a[i + t]; a2 ^= a[i + 2 * t]; a3 ^= a[i + 3 * t]; }\n"
"  for (; i < e; i += t) a0 ^= a[i];\n"
"  uint4 acc = a0 ^ a1 ^ a2 ^ a3; SINK(acc, out, g + 1) }\n"
"kernel void read_2buf(device const uint4 *a [[buffer(0)]], device uint *out [[buffer(1)]], constant P &p [[buffer(2)]],\n"
"    device const uint4 *b [[buffer(3)]], uint tid [[thread_position_in_grid]], uint n [[threads_per_grid]]) {\n"
"  uint4 a0 = 0, a1 = 0, a2 = 0, a3 = 0; uint e = p.n; uint i = tid;\n"
"  for (; i + n < e; i += 2 * n) { a0 ^= a[i]; a1 ^= b[i]; a2 ^= a[i + n]; a3 ^= b[i + n]; }\n"
"  for (; i < e; i += n) { a0 ^= a[i]; a1 ^= b[i]; }\n"
"  uint4 acc = a0 ^ a1 ^ a2 ^ a3; SINK(acc, out, 0) }\n"
"kernel void sum_f4(device const float4 *a [[buffer(0)]], device float *out [[buffer(1)]], constant P &p [[buffer(2)]],\n"
"    uint tid [[thread_position_in_grid]], uint n [[threads_per_grid]]) {\n"
"  float4 s = 0; uint e = p.base + p.n;\n"
"  for (uint i = p.base + tid; i < e; i += n) s += a[i];\n"
"  float v = s.x + s.y + s.z + s.w; if (v == 1234.5f) out[0] = v; }\n"
"kernel void fill(device uint4 *a [[buffer(0)]], constant P &p [[buffer(2)]], uint tid [[thread_position_in_grid]],\n"
"    uint n [[threads_per_grid]]) {\n"
"  for (uint i = tid; i < p.n; i += n) { uint x = (i + p.base) * 2654435761u; a[i] = uint4(x, x ^ 0x5bd1e995u, x + 0x27d4eb2fu, ~x); } }\n";

typedef struct { uint32_t n, base, chunk, pad; } P;

static id<MTLDevice> dev;
static id<MTLCommandQueue> q;
static NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *pso;
static id<MTLBuffer> sink;

static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
static double median(double *v, int n) { qsort(v, n, sizeof(double), cmpd); return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]); }
static double maxd(double *v, int n) { double m = v[0]; for (int i = 1; i < n; i++) if (v[i] > m) m = v[i]; return m; }

static void fillBuffer(id<MTLBuffer> b, uint32_t seed) {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    P p = { (uint32_t)(b.length / 16), seed, 0, 0 };
    [e setComputePipelineState:pso[@"fill"]];
    [e setBuffer:b offset:0 atIndex:0];
    [e setBytes:&p length:sizeof p atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake(40 * 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
}

static id<MTLBuffer> newFilled(size_t bytes, uint32_t seed) {
    id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
    if (!b) { fprintf(stderr, "allocation of %zu bytes failed\n", bytes); exit(2); }
    fillBuffer(b, seed);
    return b;
}

static void encodeRead(id<MTLComputeCommandEncoder> e, NSString *k, id<MTLBuffer> a, id<MTLBuffer> b2, uint32_t n, uint32_t base,
                       uint32_t tgs, uint32_t tsz) {
    P p = { n, base, (n + tgs - 1) / tgs, 0 };
    [e setComputePipelineState:pso[k]];
    [e setBuffer:a offset:0 atIndex:0];
    [e setBuffer:sink offset:0 atIndex:1];
    [e setBytes:&p length:sizeof p atIndex:2];
    if (b2) [e setBuffer:b2 offset:0 atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(tsz, 1, 1)];
}

static double gpuSeconds(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) { fprintf(stderr, "command buffer failed: %s\n", cb.error.description.UTF8String); exit(3); }
    return cb.GPUEndTime - cb.GPUStartTime;
}

// ---------------------------------------------------------------------------------------------------------------- bw
static void bw(int reps) {
    const size_t G4 = (size_t)1 << 32, KV = (size_t)128 << 20;
    printf("## bw: read bandwidth, GPU time from command-buffer timestamps, %d repeats each, GB/s median (best)\n", reps);
    id<MTLBuffer> big = newFilled(G4, 1);
    id<MTLBuffer> h1 = newFilled(G4 / 2, 2), h2 = newFilled(G4 / 2, 3);
    NSMutableArray<id<MTLBuffer>> *kv = [NSMutableArray array];
    for (int i = 0; i < 32; i++) [kv addObject:newFilled(KV, 100 + i)];
    struct { const char *k; uint32_t tgs, tsz; } cfg[] = {
        {"sum_f4", 1280, 256}, {"read_gs1", 1280, 256}, {"read_gs4", 320, 256}, {"read_gs4", 1280, 256}, {"read_gs4", 5120, 256},
        {"read_gs4", 320, 1024}, {"read_gs4", 1280, 1024}, {"read_blk4", 1280, 256}, {"read_blk4", 5120, 256}, {"read_blk4", 20480, 256},
        {"read_blk4", 1280, 1024}, {"read_2buf", 1280, 256}, {"read_2buf", 5120, 256},
    };
    int nc = sizeof cfg / sizeof cfg[0];
    double *v4 = calloc(reps, sizeof(double)), *vk = calloc(reps, sizeof(double));
    for (int c = 0; c < nc; c++) {
        NSString *k = @(cfg[c].k);
        BOOL two = [k isEqualToString:@"read_2buf"];
        for (int r = -2; r < reps; r++) {          // 2 discarded warm-up repeats
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            if (two) encodeRead(e, k, h1, h2, (uint32_t)(G4 / 2 / 16), 0, cfg[c].tgs, cfg[c].tsz);
            else encodeRead(e, k, big, nil, (uint32_t)(G4 / 16), 0, cfg[c].tgs, cfg[c].tsz);
            [e endEncoding];
            double t = gpuSeconds(cb);
            if (r >= 0) v4[r] = G4 / t / 1e9;
        }
        if (!two) for (int r = -1; r < reps; r++) {   // 32 cold 128 MiB reads in one serial encoder (attention-sized)
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            for (int i = 0; i < 32; i++) encodeRead(e, k, kv[i], nil, (uint32_t)(KV / 16), 0, cfg[c].tgs, cfg[c].tsz);
            [e endEncoding];
            double t = gpuSeconds(cb);
            if (r >= 0) vk[r] = 32.0 * KV / t / 1e9;
        }
        printf("bw %-10s tgs %6u x %4u | 4 GiB: %6.1f (max %6.1f) | 32 x 128 MiB cold: ", cfg[c].k, cfg[c].tgs, cfg[c].tsz,
               median(v4, reps), maxd(v4, reps));
        if (two) printf("    -\n"); else printf("%6.1f (max %6.1f)\n", median(vk, reps), maxd(vk, reps));
        fflush(stdout);
    }
    free(v4); free(vk);
}

// -------------------------------------------------------------------------------------------------------------- step
typedef struct { uint32_t bytes, tgs, tsz; int barrier; int merge; } D;   // merge: layer index for mode M (-1: own)

static int buildStep(D *d, int depth, int tinyOnly) {
    // Bytes per dispatch for Llama 3.1 8B Q4_K_M, the fused arm (fused q|k|v on the 16 Q4_K-v layers; q, k, v separate on
    // the 16 Q6_K-v layers). Q4_K 0.5625 B/weight, Q6_K 0.8203 B/weight, KV FP16 (8 heads x 128, K and V).
    const uint32_t T = 8192;                    // a tiny kernel: one 8 KiB activation row
    uint32_t attn = (uint32_t)((size_t)depth * 8 * 128 * 2 * 2);
    int n = 0;
#define ADD(B, G, S, BAR, L) d[n++] = (D){ tinyOnly ? T : (B), tinyOnly ? 1 : (G), tinyOnly ? 64 : (S), BAR, L }
    ADD(T, 1, 64, 1, -1);                                            // embedding
    for (int l = 0; l < 32; l++) {
        int q6v = l % 2;                                             // 16 + 16 (the real split is not alternating; irrelevant here)
        ADD(T, 1, 256, 1, l);                                        // attention norm
        if (!q6v) ADD(14155776, 384, 256, 1, l);                     // fused q|k|v, 6144 x 4096 Q4_K
        else {
            ADD(9437184, 256, 256, 1, l);                            // q, 4096 x 4096 Q4_K
            ADD(2359296, 64, 256, 0, l);                             // k, 1024 x 4096 Q4_K (independent of q)
            ADD(3440640, 64, 256, 0, l);                             // v, 1024 x 4096 Q6_K (independent of q, k)
        }
        ADD(T, 1, 64, 1, l);                                         // RoPE q
        ADD(T / 4, 1, 64, 0, l);                                     // RoPE k (independent of RoPE q)
        ADD(T / 2, 1, 64, 1, l);                                     // KV write (after RoPE k)
        ADD(attn, 256, 128, 1, l);                                   // decode attention (C2.4)
        ADD(T, 32, 32, 1, l);                                        // combine / reduce
        ADD(9437184, 256, 256, 1, l);                                // o, with the residual
        ADD(T, 1, 256, 1, l);                                        // FFN norm
        ADD(66060288, 1792, 256, 1, l);                              // fused up+gate, 2 x 14336 x 4096 Q4_K
        ADD(q6v ? 48168960 : 33030144, 2048, 64, 1, l);              // down, Q6_K or Q4_K, with the residual
    }
    ADD(T, 1, 256, 1, 32);                                           // final norm
    ADD(430964736, 8016, 256, 1, 32);                                // head, 128256 x 4096 Q6_K
    ADD(T, 32, 256, 1, 33);                                          // sampler (2)
    ADD(T, 1, 256, 1, 33);
#undef ADD
    return n;
}

static id<MTLBuffer> pool;
static size_t poolCursor;
static const size_t POOL = (size_t)6 << 30;

static uint32_t take(uint32_t bytes) {                               // a cold region of the pool, in uint4 units
    size_t b = ((size_t)bytes + 255) & ~(size_t)255;
    if (poolCursor + b > POOL) poolCursor = 0;
    uint32_t base = (uint32_t)(poolCursor / 16);
    poolCursor += b;
    return base;
}

static double runStep(D *d, int n, char mode) {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> e = (mode == 'B' || mode == 'D')
        ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : [cb computeCommandEncoder];
    if (mode == 'M') {
        for (int i = 0; i < n;) {                                    // one dispatch per merge group, its total bytes
            int g = d[i].merge; size_t bytes = 0; int j = i;
            while (j < n && d[j].merge == g && (g >= 0 || j == i)) { bytes += d[j].bytes; j++; }
            uint32_t tgs = bytes < 65536 ? 1 : 2048;
            encodeRead(e, @"read_blk4", pool, nil, (uint32_t)(bytes / 16), take((uint32_t)bytes), tgs, 256);
            i = j;
        }
    } else {
        for (int i = 0; i < n; i++) {
            if (i > 0 && (mode == 'B' || (mode == 'D' && d[i].barrier))) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
            NSString *k = (mode == 'A' && (i & 1)) ? @"read_blk4b" : @"read_blk4";
            encodeRead(e, k, pool, nil, d[i].bytes / 16, take(d[i].bytes), d[i].tgs, d[i].tsz);
        }
    }
    [e endEncoding];
    return gpuSeconds(cb);
}

static void step(int rounds) {
    printf("## step: synthetic decode step, one command buffer per step, GPU ms per step, median over %d rounds (p10-p90)\n", rounds);
    pool = newFilled(POOL, 7);
    D d[512];
    const char *modes = "SABDM";                                     // 'A' = S2, alternating pipelines
    struct { const char *name; int depth, tiny; } prof[] = { {"4K", 4096, 0}, {"32K", 32768, 0}, {"tiny", 4096, 1} };
    for (int p = 0; p < 3; p++) {
        int n = buildStep(d, prof[p].depth, prof[p].tiny);
        int nm = (int)strlen(modes);
        int groups = 0; for (int i = 0; i < n; i++) if (i == 0 || d[i].merge != d[i - 1].merge || d[i].merge < 0) groups++;
        int bars = 0; for (int i = 1; i < n; i++) bars += d[i].barrier;
        double *v[8]; for (int m = 0; m < nm; m++) v[m] = calloc(rounds, sizeof(double));
        for (int r = -3; r < rounds; r++)                            // modes rotated per round (A/B interleaved)
            for (int k = 0; k < nm; k++) {
                int m = (k + (r < 0 ? 0 : r)) % nm;
                if (prof[p].tiny && modes[m] == 'M') continue;
                double t = runStep(d, n, modes[m]) * 1e3;
                if (r >= 0) v[m][r] = t;
            }
        double med[8];
        printf("step %-4s: %d dispatches (D mode: %d barriers; M mode: %d dispatches)\n", prof[p].name, n, bars, groups);
        for (int m = 0; m < nm; m++) {
            if (prof[p].tiny && modes[m] == 'M') { med[m] = 0; continue; }
            double *s = v[m]; qsort(s, rounds, sizeof(double), cmpd);
            med[m] = median(s, rounds);
            printf("   %s  %8.3f ms  (%8.3f-%8.3f)\n", modes[m] == 'A' ? "S2" : (char[]){modes[m], ' ', 0}, med[m],
                   s[rounds / 10], s[rounds * 9 / 10]);
        }
        if (!prof[p].tiny) {
            double M = med[4];
            printf("   per removed dispatch vs M: S %.2f us, S2 %.2f us, B %.2f us, D %.2f us (over %d dispatches)\n",
                   (med[0] - M) * 1e3 / (n - groups), (med[1] - M) * 1e3 / (n - groups), (med[2] - M) * 1e3 / (n - groups),
                   (med[3] - M) * 1e3 / (n - groups), n - groups);
            printf("   per step: S - M %.3f ms, B - M %.3f ms, D - M %.3f ms; S - B %.3f ms, S - D %.3f ms\n",
                   med[0] - M, med[2] - M, med[3] - M, med[0] - med[2], med[0] - med[3]);
        } else {
            printf("   per dispatch: S %.2f us, S2 %.2f us, B %.2f us, D %.2f us\n", med[0] * 1e3 / n, med[1] * 1e3 / n,
                   med[2] * 1e3 / n, med[3] * 1e3 / n);
        }
        for (int m = 0; m < nm; m++) free(v[m]);
        fflush(stdout);
    }
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        const char *what = argc > 1 ? argv[1] : "all";
        int rounds = argc > 2 ? atoi(argv[2]) : 0;
        dev = MTLCreateSystemDefaultDevice();
        q = [dev newCommandQueue];
        NSError *err = nil;
        MTLCompileOptions *o = [MTLCompileOptions new];
        o.mathMode = MTLMathModeSafe;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@(SRC) options:o error:&err];
        if (!lib) { fprintf(stderr, "compile: %s\n", err.description.UTF8String); return 1; }
        pso = [NSMutableDictionary dictionary];
        for (NSString *k in @[@"read_gs1", @"read_gs4", @"read_blk4", @"read_blk4b", @"read_2buf", @"sum_f4", @"fill"]) {
            id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:k] error:&err];
            if (!p) { fprintf(stderr, "pipeline %s: %s\n", k.UTF8String, err.description.UTF8String); return 1; }
            pso[k] = p;
        }
        sink = [dev newBufferWithLength:1 << 20 options:MTLResourceStorageModePrivate];
        printf("device %s, max buffer %.1f GiB, recommended working set %.1f GiB\n", dev.name.UTF8String,
               dev.maxBufferLength / 1073741824.0, dev.recommendedMaxWorkingSetSize / 1073741824.0);
        if (!strcmp(what, "bw") || !strcmp(what, "all")) bw(rounds > 0 ? rounds : 12);
        if (!strcmp(what, "step") || !strcmp(what, "all")) step(rounds > 0 ? rounds : 40);
        if (!strcmp(what, "smoke")) { bw(1); step(2); }
    }
    return 0;
}
