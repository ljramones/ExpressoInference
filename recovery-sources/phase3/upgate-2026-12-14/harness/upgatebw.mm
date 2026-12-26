// Phase 3 item C (the maintainer, 2026-12-14 10:00): what makes the 525.7 GB/s read pattern fast, and which block
// assignment of the fused up+gate GEMV could get there. One Metal harness, GPU time from command-buffer timestamps,
// unprofiled, every configuration interleaved per round (the order rotated each round), the first two rounds discarded.
//
// Part A, read patterns (window E's read_blk4 family, phase3/dispatch-bw/dispatchbw.m), 32 cold 128 MiB buffers, one
// dispatch per buffer in one serial encoder (4 GiB per command buffer), uint4 loads, an xor sink:
//   A1  bytes per threadgroup: contiguous blocks, block g read by group g (launch order = address order), 1.6-105 KB;
//   A1b threads per group at a fixed block size (64 / 256 / 1024), so loads per thread vary independently;
//   A2  one 4 GiB dispatch with 6.5 KB and 210 KB blocks (the per-dispatch ramp and tail against the block size);
//   A3  launch order against address order at 6.5 KB: reversed, a stride permutation (consecutive groups ~4 MB apart),
//       shuffles inside windows of 64 and 1024 groups (the in-flight window stays compact, the order inside it doesn't);
//   A4  concurrent streams: each group's 6.5 KB (or 26 KB) as S interleaved segments from S regions, S = 2, 4, 8.
// Part B, the fused up+gate shape (2 x 14336 x 4096 Q4_K: codes then the 16-byte super-block records at uint4
// 1835008), 32 layers of distinct up and gate buffers (2.11 GB, cold), one dispatch per layer:
//   base     the shipped kernel (gemm_q4k_fused_up_gate.metal from the DMK resources, TPC = 32): 8 outputs per
//            256-thread group, 1792 groups, the group-memory tree;
//   ugv      the same per-unit arithmetic (a port of the generated code) with RPG outputs per group (32 threads each)
//            and CPS outputs per simdgroup, the 16-accumulator tree as shuffles (the same adds);
//   ugpre    ugv with every load of the four steps issued first;
//   ugsplit  one output per simdgroup, lanes 0-15 the up row and 16-31 the gate row (16 threads per output: the same
//            sequence of adds per accumulator as the paired mapping);
//   ugmem    the shipped kernel's loads only (codes and records of both matrices, no arithmetic): the pattern's ceiling.
// Each real variant's FP16 output for layer 0 is compared with base's, bit for bit.
//
// Build: clang++ -std=c++17 -fobjc-arc -O2 -framework Metal -framework Foundation upgatebw.mm -o upgatebw
// Usage: upgatebw GENERATED_METAL ROUNDS [a|b|all]   (under the GPU lock, display off)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include <string>
#include <algorithm>

static const char *SRC = R"MSL(
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
#include <metal_stdlib>
using namespace metal;
struct Q { uint n; uint chunk; uint groups; uint mode; uint mult; uint window; uint base; uint pad1; };
#define SINK(acc, out, idx) { uint v_ = acc.x ^ acc.y ^ acc.z ^ acc.w; if (v_ == 0x9e3779b9u) out[idx] = v_; }
constant uint SEGS [[function_constant(0)]];
constant uint CPS [[function_constant(1)]];

inline uint blockOf(uint g, constant Q &p) {
  if (p.mode == 1) return p.groups - 1 - g;
  if (p.mode == 2) return uint((ulong(g) * p.mult) % p.groups);
  if (p.mode == 3) { uint w = g / p.window, r = g % p.window; return w * p.window + (r * p.mult) % p.window; }
  return g;
}
kernel void rd(device const uint4 *a [[buffer(0)]], device uint *out [[buffer(1)]], constant Q &p [[buffer(2)]],
    uint g [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]], uint t [[threads_per_threadgroup]]) {
  uint s = p.base + blockOf(g, p) * p.chunk; uint e = min(s + p.chunk, p.base + p.n);
  uint4 a0 = 0, a1 = 0, a2 = 0, a3 = 0; uint i = s + lid;
  for (; i + 3 * t < e; i += 4 * t) { a0 ^= a[i]; a1 ^= a[i + t]; a2 ^= a[i + 2 * t]; a3 ^= a[i + 3 * t]; }
  for (; i < e; i += t) a0 ^= a[i];
  uint4 acc = a0 ^ a1 ^ a2 ^ a3; SINK(acc, out, g) }
kernel void rds(device const uint4 *a [[buffer(0)]], device uint *out [[buffer(1)]], constant Q &p [[buffer(2)]],
    uint g [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]], uint t [[threads_per_threadgroup]]) {
  uint b = blockOf(g, p); uint seg = p.chunk / SEGS, region = p.n / SEGS;
  uint4 acc = 0;
  for (uint k = lid; k < seg; k += t) {
    uint4 v[8];
    for (uint j = 0; j < SEGS; j++) v[j] = a[j * region + b * seg + k];
    for (uint j = 0; j < SEGS; j++) acc ^= v[j];
  }
  SINK(acc, out, g) }
kernel void fill(device uint4 *a [[buffer(0)]], constant Q &p [[buffer(2)]], uint tid [[thread_position_in_grid]],
    uint n [[threads_per_grid]]) {
  for (uint i = tid; i < p.n; i += n) { uint x = (i + p.mode) * 2654435761u; a[i] = uint4(x, x ^ 0x5bd1e995u, x + 0x27d4eb2fu, ~x); } }
// the Q4_K records of an up/gate buffer: d and dmin finite (|x| < 2), the scale bytes as filled
kernel void fixrec(device uint4 *a [[buffer(0)]], constant Q &p [[buffer(2)]], uint tid [[thread_position_in_grid]],
    uint n [[threads_per_grid]]) {
  for (uint i = p.chunk + tid; i < p.n; i += n) { uint4 v = a[i]; v.x &= 0x1FFF1FFFu; a[i] = v; } }

// ------------------------------------------------------------------------------------------------ the up+gate shape
constant uint PV = 1835008u;   // 14336 * 4096 / 32: the records' first uint4
inline float f16(uint h) { return float(as_type<half>(ushort(h & 65535u))); }
inline float2 subblockScale(uint4 p, uint sb) {
  uint shift = 8u * (sb & 3u);
  uint a = p.y >> shift, b = p.z >> shift, c = p.w >> shift;
  bool lo = sb < 4u;
  uint sc = lo ? a & 63u : (c & 15u) | (((a >> 6u) & 3u) << 4u);
  uint mn = lo ? b & 63u : ((c >> 4u) & 15u) | (((b >> 6u) & 3u) << 4u);
  return float2(f16(p.x) * float(sc), f16(p.x >> 16u) * float(mn));
}
// One unit's (up, gate) term: the generated kernel's arithmetic (fma chain from 0 in order of k, sum a as v0 + v1 + ...)
inline float2 unitTerm(uint4 uc, uint4 gc, uint4 ur, uint4 gr, uint unit, device const uint4 *act) {
  float2 us = subblockScale(ur, unit % 8u), gs = subblockScale(gr, unit % 8u);
  float2 dot = float2(0.0);
  float v[32];
  for (uint c = 0; c < 4; c++) {
    uint4 av = act[unit * 4u + c];
    uint2 codes = uint2(uc[c], gc[c]);
    for (uint i = 0; i < 8; i++) {
      float value = f16(av[i / 2] >> (16u * (i % 2)));
      v[c * 8 + i] = value;
      dot = fma(float2(value), float2((codes >> uint2(4u * i)) & uint2(15u)), dot);
    }
  }
  float sumA = v[0];
  for (uint i = 1; i < 32; i++) sumA = sumA + v[i];
  return float2(us.x, gs.x) * dot - float2(us.y, gs.y) * float2(sumA);
}
inline float scalarTerm(uint4 codes, uint4 rec, uint unit, device const uint4 *act) {
  float2 sc = subblockScale(rec, unit % 8u);
  float dot = 0.0;
  float v[32];
  for (uint c = 0; c < 4; c++) {
    uint4 av = act[unit * 4u + c];
    for (uint i = 0; i < 8; i++) {
      float value = f16(av[i / 2] >> (16u * (i % 2)));
      v[c * 8 + i] = value;
      dot = fma(value, float((codes[c] >> (4u * i)) & 15u), dot);
    }
  }
  float sumA = v[0];
  for (uint i = 1; i < 32; i++) sumA = sumA + v[i];
  return sc.x * dot - sc.y * sumA;
}
inline float2 tree16(float2 x, uint lane) {
  for (ushort w = 8; w > 0; w /= 2) {
    float2 y = float2(simd_shuffle_down(x.x, w), simd_shuffle_down(x.y, w));
    if (lane < w) x = x + y;
  }
  return x;
}
inline half epilogue(float2 sums) { return half(sums.y / (1.0 + exp(- sums.y)) * float(half(sums.x))); }

kernel void ugv(device const uint4 *act [[buffer(0)]], device const uint4 *up [[buffer(1)]], device const uint4 *gate [[buffer(2)]],
    device half *res [[buffer(3)]], uint g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
  uint col0 = (g * sgs + sg) * CPS;
  float2 acc[2] = { float2(0.0), float2(0.0) };
  ushort partner = ushort((lane + 16u) & 31u);
  for (uint s = 0; s < 4; s++) {
    uint unit = lane + 32u * s;
    for (uint c = 0; c < CPS; c++) {
      uint address = (col0 + c) * 128u + unit;
      float2 term = unitTerm(up[address], gate[address], up[PV + address / 8u], gate[PV + address / 8u], unit, act);
      float2 next = float2(simd_shuffle(term.x, partner), simd_shuffle(term.y, partner));
      if (lane < 16u) acc[c] = acc[c] + term + next;
    }
  }
  for (uint c = 0; c < CPS; c++) {
    float2 x = tree16(acc[c], lane);
    if (lane == 0u) res[col0 + c] = epilogue(x);
  }
}
// ugv (one output per simdgroup) with the shipped kernel's group-memory tree and barriers: the tree's share
kernel void ugvt(device const uint4 *act [[buffer(0)]], device const uint4 *up [[buffer(1)]], device const uint4 *gate [[buffer(2)]],
    device half *res [[buffer(3)]], uint g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sgs [[simdgroups_per_threadgroup]], uint lid [[thread_index_in_threadgroup]]) {
  threadgroup float2 partial[512];
  uint col = g * sgs + sg;
  float2 acc = float2(0.0);
  ushort partner = ushort((lane + 16u) & 31u);
  for (uint s = 0; s < 4; s++) {
    uint unit = lane + 32u * s, address = col * 128u + unit;
    float2 term = unitTerm(up[address], gate[address], up[PV + address / 8u], gate[PV + address / 8u], unit, act);
    float2 next = float2(simd_shuffle(term.x, partner), simd_shuffle(term.y, partner));
    if (lane < 16u) acc = acc + term + next;
  }
  partial[lid] = acc;
  for (uint w = 8; w > 0; w /= 2) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < w) partial[lid] = partial[lid] + partial[lid + w];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0u) res[col] = epilogue(partial[lid]);
}
// ugvt at one output per 32-thread group with a 32-entry partial array (256 bytes: the tree's own need)
kernel void ugvt32(device const uint4 *act [[buffer(0)]], device const uint4 *up [[buffer(1)]], device const uint4 *gate [[buffer(2)]],
    device half *res [[buffer(3)]], uint g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float2 partial[32];
  uint col = g;
  float2 acc = float2(0.0);
  ushort partner = ushort((lane + 16u) & 31u);
  for (uint s = 0; s < 4; s++) {
    uint unit = lane + 32u * s, address = col * 128u + unit;
    float2 term = unitTerm(up[address], gate[address], up[PV + address / 8u], gate[PV + address / 8u], unit, act);
    float2 next = float2(simd_shuffle(term.x, partner), simd_shuffle(term.y, partner));
    if (lane < 16u) acc = acc + term + next;
  }
  partial[lane] = acc;
  for (uint w = 8; w > 0; w /= 2) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < w) partial[lane] = partial[lane] + partial[lane + w];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0u) res[col] = epilogue(partial[lane]);
}
// ugv, one output per simdgroup, with a threadgroup allocation of the encoder's length (occupancy: groups per core)
kernel void ugvo(device const uint4 *act [[buffer(0)]], device const uint4 *up [[buffer(1)]], device const uint4 *gate [[buffer(2)]],
    device half *res [[buffer(3)]], threadgroup float *pad [[threadgroup(0)]], uint g [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
  uint col = g * sgs + sg;
  float2 acc = float2(0.0);
  ushort partner = ushort((lane + 16u) & 31u);
  for (uint s = 0; s < 4; s++) {
    uint unit = lane + 32u * s, address = col * 128u + unit;
    float2 term = unitTerm(up[address], gate[address], up[PV + address / 8u], gate[PV + address / 8u], unit, act);
    float2 next = float2(simd_shuffle(term.x, partner), simd_shuffle(term.y, partner));
    if (lane < 16u) acc = acc + term + next;
  }
  float2 x = tree16(acc, lane);
  if (lane == 0u) res[col] = epilogue(x);
  if (x.x == 1234.5f) pad[lane] = x.y;   // keeps the allocation
}
kernel void ugpre(device const uint4 *act [[buffer(0)]], device const uint4 *up [[buffer(1)]], device const uint4 *gate [[buffer(2)]],
    device half *res [[buffer(3)]], uint g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
  uint col = g * sgs + sg;
  ushort partner = ushort((lane + 16u) & 31u);
  uint4 uc[4], gc[4], ur[4], gr[4];
  for (uint s = 0; s < 4; s++) {
    uint address = col * 128u + lane + 32u * s;
    uc[s] = up[address]; gc[s] = gate[address]; ur[s] = up[PV + address / 8u]; gr[s] = gate[PV + address / 8u];
  }
  float2 acc = float2(0.0);
  for (uint s = 0; s < 4; s++) {
    float2 term = unitTerm(uc[s], gc[s], ur[s], gr[s], lane + 32u * s, act);
    float2 next = float2(simd_shuffle(term.x, partner), simd_shuffle(term.y, partner));
    if (lane < 16u) acc = acc + term + next;
  }
  float2 x = tree16(acc, lane);
  if (lane == 0u) res[col] = epilogue(x);
}
kernel void ugsplit(device const uint4 *act [[buffer(0)]], device const uint4 *up [[buffer(1)]], device const uint4 *gate [[buffer(2)]],
    device half *res [[buffer(3)]], uint g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
  uint col = g * sgs + sg;
  uint t = lane & 15u;
  device const uint4 *w = lane < 16u ? up : gate;
  float acc = 0.0;
  for (uint s = 0; s < 8; s++) {
    uint unit = t + 16u * s, address = col * 128u + unit;
    acc = acc + scalarTerm(w[address], w[PV + address / 8u], unit, act);
  }
  for (ushort k = 8; k > 0; k /= 2) { float y = simd_shuffle_down(acc, k); if (t < k) acc = acc + y; }
  float gsum = simd_shuffle(acc, ushort(16));
  if (lane == 0u) res[col] = epilogue(float2(acc, gsum));
}
kernel void ugmem(device const uint4 *act [[buffer(0)]], device const uint4 *up [[buffer(1)]], device const uint4 *gate [[buffer(2)]],
    device uint *out [[buffer(3)]], uint g [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],
    uint t [[threads_per_threadgroup]]) {
  uint lane = lid & 31u, column = g * (t / 32u) + lid / 32u;
  uint4 acc = 0;
  for (uint s = 0; s < 4; s++) {   // SEGS: which of up codes (1), gate codes (2), up records (4), gate records (8)
    uint address = column * 128u + lane + 32u * s;
    if (SEGS & 1u) acc ^= up[address];
    if (SEGS & 2u) acc ^= gate[address];
    if (SEGS & 4u) acc ^= up[PV + address / 8u];
    if (SEGS & 8u) acc ^= gate[PV + address / 8u];
  }
  SINK(acc, out, g)
}
)MSL";

typedef struct { uint32_t n, chunk, groups, mode, mult, window, base, pad1; } Q;

static const int PASSES = 4;   // Part B: passes over the 32 layers per command buffer
static id<MTLDevice> dev;
static id<MTLCommandQueue> q;
static id<MTLLibrary> lib, genLib;
static id<MTLBuffer> sink;

static id<MTLComputePipelineState> pipe(id<MTLLibrary> l, NSString *name, int segs, int cps, int tpcIndex4) {
    MTLFunctionConstantValues *fc = [MTLFunctionConstantValues new];
    uint32_t s = segs, c = cps, t = tpcIndex4;
    if (l == genLib) [fc setConstantValue:&t type:MTLDataTypeUInt atIndex:4];
    else { [fc setConstantValue:&s type:MTLDataTypeUInt atIndex:0]; [fc setConstantValue:&c type:MTLDataTypeUInt atIndex:1]; }
    NSError *err = nil;
    id<MTLFunction> f = [l newFunctionWithName:name constantValues:fc error:&err];
    if (!f) { fprintf(stderr, "function %s: %s\n", name.UTF8String, err.description.UTF8String); exit(1); }
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&err];
    if (!p) { fprintf(stderr, "pipeline %s: %s\n", name.UTF8String, err.description.UTF8String); exit(1); }
    return p;
}

static double gpuSeconds(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) { fprintf(stderr, "command buffer failed: %s\n", cb.error.description.UTF8String); exit(3); }
    return cb.GPUEndTime - cb.GPUStartTime;
}

static void run1(id<MTLComputePipelineState> p, id<MTLBuffer> b, Q qq, uint32_t tgs, uint32_t tsz) {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:p];
    [e setBuffer:b offset:0 atIndex:0];
    [e setBytes:&qq length:sizeof qq atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(tsz, 1, 1)];
    [e endEncoding];
    gpuSeconds(cb);
}

struct Cfg {
    std::string name, kernel; char part; int big; uint32_t groups, threads, mode, mult, window; int segs, cps; bool gen; int split;
    id<MTLComputePipelineState> p; std::vector<double> gbs; bool checked; std::string bits; uint32_t tgmem = 0;
};

int main(int argc, const char **argv) {
    @autoreleasepool {
        if (argc < 3) { fprintf(stderr, "usage: upgatebw GENERATED_METAL ROUNDS [a|b|all]\n"); return 2; }
        int rounds = atoi(argv[2]);
        const char *what = argc > 3 ? argv[3] : "all";
        bool doA = !strcmp(what, "a") || !strcmp(what, "all"), doB = !strcmp(what, "b") || !strcmp(what, "all");
        dev = MTLCreateSystemDefaultDevice();
        q = [dev newCommandQueue];
        NSError *err = nil;
        MTLCompileOptions *o = [MTLCompileOptions new];
        o.mathMode = MTLMathModeSafe;
        if (@available(macOS 15.0, *)) o.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        lib = [dev newLibraryWithSource:@(SRC) options:o error:&err];
        if (!lib) { fprintf(stderr, "compile: %s\n", err.description.UTF8String); return 1; }
        NSString *gen = [NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:&err];
        if (!gen) { fprintf(stderr, "MISSING INPUT %s\n", argv[1]); return 1; }
        genLib = [dev newLibraryWithSource:gen options:o error:&err];
        if (!genLib) { fprintf(stderr, "compile generated: %s\n", err.description.UTF8String); return 1; }
        sink = [dev newBufferWithLength:1 << 22 options:MTLResourceStorageModePrivate];
        printf("device %s; %d rounds (2 more discarded), configurations interleaved, order rotated per round, one buffer in flight, Part B %d passes per buffer\n", dev.name.UTF8String, rounds, PASSES);

        const size_t KV = (size_t)128 << 20, G4 = (size_t)1 << 32;
        const uint32_t KVN = (uint32_t)(KV / 16);
        std::vector<Cfg> cfg;
        auto A = [&](std::string n, const char *k, int big, uint32_t g, uint32_t t, uint32_t mode, uint32_t mult, uint32_t win, int segs) {
            cfg.push_back({n, k, 'A', big, g, t, mode, mult, win, segs, 0, false, 1, nil, {}, false, ""});
        };
        auto B = [&](std::string n, const char *k, uint32_t g, uint32_t t, int cps, bool gen, int mask = 15) {
            cfg.push_back({n, k, 'B', 0, g, t, 0, 0, 0, mask, cps, gen, 1, nil, {}, false, ""});
        };
        if (doA) {
            for (uint32_t g : {1280u, 2560u, 5120u, 10240u, 20480u, 40960u, 81920u}) {
                char n[96]; snprintf(n, sizeof n, "A1 block %6.1f KB, %u x 256", KV / 1024.0 / g, g); A(n, "rd", 0, g, 256, 0, 0, 0, 1);
            }
            A("A1b block 6.5 KB, 20480 x 64", "rd", 0, 20480, 64, 0, 0, 0, 1);
            A("A1b block 6.5 KB, 20480 x 1024", "rd", 0, 20480, 1024, 0, 0, 0, 1);
            A("A1b block 26 KB, 5120 x 1024", "rd", 0, 5120, 1024, 0, 0, 0, 1);
            A("A1b block 1.6 KB, 81920 x 64", "rd", 0, 81920, 64, 0, 0, 0, 1);
            A("A2 one 4 GiB dispatch, 6.5 KB, 655360 x 256", "rd", 1, 655360, 256, 0, 0, 0, 1);
            A("A2 one 4 GiB dispatch, 210 KB, 20480 x 256", "rd", 1, 20480, 256, 0, 0, 0, 1);
            A("A3 6.5 KB, reversed order", "rd", 0, 20480, 256, 1, 0, 0, 1);
            A("A3 6.5 KB, stride permutation (4 MB apart)", "rd", 0, 20480, 256, 2, 641, 0, 1);
            A("A3 6.5 KB, shuffled in windows of 64 (416 KB)", "rd", 0, 20480, 256, 3, 29, 64, 1);
            A("A3 6.5 KB, shuffled in windows of 1024 (6.6 MB)", "rd", 0, 20480, 256, 3, 397, 1024, 1);
            A("A4 6.5 KB as 2 streams", "rds", 0, 20480, 256, 0, 0, 0, 2);
            A("A4 6.5 KB as 4 streams", "rds", 0, 20480, 256, 0, 0, 0, 4);
            A("A4 6.5 KB as 8 streams", "rds", 0, 20480, 256, 0, 0, 0, 8);
            A("A4 6.5 KB as 1 stream (rds)", "rds", 0, 20480, 256, 0, 0, 0, 1);
            A("A4 26 KB as 4 streams", "rds", 0, 5120, 256, 0, 0, 0, 4);
            A("A5 6.5 KB, 64 MiB dispatches (64 per buffer)", "rd", 0, 10240, 256, 0, 0, 0, 1); cfg.back().split = 2;
            A("A5 6.5 KB, 32 MiB dispatches (128 per buffer)", "rd", 0, 5120, 256, 0, 0, 0, 1); cfg.back().split = 4;
            A("A5 105 KB, 32 MiB dispatches", "rd", 0, 320, 256, 0, 0, 0, 1); cfg.back().split = 4;
        }
        if (doB) {
            B("B base: shipped kernel, 8 outputs/group, 1792 x 256", "gemm_q4k_fused_up_gate", 1792, 256, 1, true);
            B("B base again (A/A)", "gemm_q4k_fused_up_gate", 1792, 256, 1, true);
            B("B ugv 8 outputs/group (shuffle tree), 1792 x 256", "ugv", 1792, 256, 1, false);
            B("B ugv 1 output/group, 14336 x 32", "ugv", 14336, 32, 1, false);
            B("B ugv 2 outputs/group, 7168 x 64", "ugv", 7168, 64, 1, false);
            B("B ugv 4 outputs/group, 3584 x 128", "ugv", 3584, 128, 1, false);
            B("B ugv 16 outputs/group, 896 x 512", "ugv", 896, 512, 1, false);
            B("B ugv 2 outputs/simdgroup, 2/group, 7168 x 32", "ugv", 7168, 32, 2, false);
            B("B ugv 2 outputs/simdgroup, 4/group, 3584 x 64", "ugv", 3584, 64, 2, false);
            B("B ugv 2 outputs/simdgroup, 8/group, 1792 x 128", "ugv", 1792, 128, 2, false);
            B("B ugvt 8 outputs/group (group-memory tree), 1792 x 256", "ugvt", 1792, 256, 1, false);
            B("B ugvt 2 outputs/group (group-memory tree), 7168 x 64", "ugvt", 7168, 64, 1, false);
            B("B ugvt 1 output/group (group-memory tree), 14336 x 32", "ugvt", 14336, 32, 1, false);
            B("B ugvt32 1 output/group (group-memory tree, 256 B), 14336 x 32", "ugvt32", 14336, 32, 1, false);
            for (uint32_t tm : {1024u, 2048u, 3072u, 3584u, 4096u, 5120u, 6144u, 8192u, 16384u}) {
                char n[96]; snprintf(n, sizeof n, "B ugvo 1 output/group, %u B group memory, 14336 x 32", tm); B(n, "ugvo", 14336, 32, 1, false); cfg.back().tgmem = tm;
            }
            for (uint32_t tm : {2048u, 4096u, 6144u, 7168u, 8192u, 10240u, 16384u}) {
                char n[96]; snprintf(n, sizeof n, "B ugvo 2 outputs/group, %u B group memory, 7168 x 64", tm); B(n, "ugvo", 7168, 64, 1, false); cfg.back().tgmem = tm;
            }
            for (uint32_t tm : {4096u, 8192u, 16384u, 32768u}) {
                char n[96]; snprintf(n, sizeof n, "B ugvo 8 outputs/group, %u B group memory, 1792 x 256", tm); B(n, "ugvo", 1792, 256, 1, false); cfg.back().tgmem = tm;
            }
            B("B ugpre 8 outputs/group, 1792 x 256", "ugpre", 1792, 256, 1, false);
            B("B ugpre 2 outputs/group, 7168 x 64", "ugpre", 7168, 64, 1, false);
            B("B ugsplit 8 outputs/group, 1792 x 256", "ugsplit", 1792, 256, 1, false);
            B("B ugsplit 2 outputs/group, 7168 x 64", "ugsplit", 7168, 64, 1, false);
            B("B ugmem loads only, 8 outputs/group, 1792 x 256", "ugmem", 1792, 256, 1, false);
            B("B ugmem loads only, 2 outputs/group, 7168 x 64", "ugmem", 7168, 64, 1, false);
            B("B ugmem loads only, 1 output/group, 14336 x 32", "ugmem", 14336, 32, 1, false);
            B("B ugmem codes only (no records), 1792 x 256", "ugmem", 1792, 256, 1, false, 3);
            B("B ugmem up only (codes + records), 1792 x 256", "ugmem", 1792, 256, 1, false, 5);
            B("B ugmem up codes only, 1792 x 256", "ugmem", 1792, 256, 1, false, 1);
        }
        for (auto &c : cfg) {
            c.p = pipe(c.gen ? genLib : lib, @(c.kernel.c_str()), c.segs, c.cps, 32);
            if (c.part == 'B') printf("pipeline %-58s max threads/group %4lu, static group memory %5lu B\n", c.name.c_str(),
                (unsigned long)c.p.maxTotalThreadsPerThreadgroup, (unsigned long)c.p.staticThreadgroupMemoryLength);
            if (c.p.maxTotalThreadsPerThreadgroup < c.threads) {
                printf("skip %s: pipeline allows %lu threads per group\n", c.name.c_str(), (unsigned long)c.p.maxTotalThreadsPerThreadgroup);
                c.groups = 0;
            }
        }
        id<MTLComputePipelineState> fill = pipe(lib, @"fill", 1, 1, 0), fixrec = pipe(lib, @"fixrec", 1, 1, 0);

        std::vector<id<MTLBuffer>> kv; id<MTLBuffer> big = nil;
        if (doA) {
            for (int i = 0; i < 32; i++) {
                id<MTLBuffer> b = [dev newBufferWithLength:KV options:MTLResourceStorageModePrivate];
                if (!b) { fprintf(stderr, "allocation failed\n"); return 2; }
                run1(fill, b, (Q){KVN, 0, 0, (uint32_t)(100 + i), 0, 0, 0, 0}, 2560, 256);
                kv.push_back(b);
            }
            big = [dev newBufferWithLength:G4 options:MTLResourceStorageModePrivate];
            if (!big) { fprintf(stderr, "allocation failed\n"); return 2; }
            run1(fill, big, (Q){(uint32_t)(G4 / 16), 0, 0, 1, 0, 0, 0, 0}, 2560, 256);
        }
        const size_t WB = (size_t)14336 * 4096 / 2 + (size_t)14336 * 16 * 16;   // 33,030,144 bytes
        const uint32_t WN = (uint32_t)(WB / 16), PVN = 1835008;
        std::vector<id<MTLBuffer>> ups, gates; id<MTLBuffer> act = nil;
        std::vector<id<MTLBuffer>> outs;
        if (doB) {
            for (int l = 0; l < 32; l++) {
                id<MTLBuffer> u = [dev newBufferWithLength:WB options:MTLResourceStorageModePrivate];
                id<MTLBuffer> g = [dev newBufferWithLength:WB options:MTLResourceStorageModePrivate];
                if (!u || !g) { fprintf(stderr, "allocation failed\n"); return 2; }
                run1(fill, u, (Q){WN, 0, 0, (uint32_t)(1000 + 2 * l), 0, 0, 0, 0}, 2560, 256);
                run1(fill, g, (Q){WN, 0, 0, (uint32_t)(1001 + 2 * l), 0, 0, 0, 0}, 2560, 256);
                run1(fixrec, u, (Q){WN, PVN, 0, 0, 0, 0, 0, 0}, 256, 256);
                run1(fixrec, g, (Q){WN, PVN, 0, 0, 0, 0, 0, 0}, 256, 256);
                ups.push_back(u); gates.push_back(g);
            }
            act = [dev newBufferWithLength:8192 options:MTLResourceStorageModeShared];
            uint16_t *h = (uint16_t *)act.contents;
            uint32_t x = 12345;
            for (int i = 0; i < 4096; i++) {   // finite FP16 activations, |a| < 4, both signs, a few zeros and -0
                x = x * 1664525u + 1013904223u;
                uint16_t v = (uint16_t)((x >> 16) & 0xBFFF);
                if ((v & 0x7C00) == 0x7C00) v &= 0xBBFF;
                if (i % 97 == 0) v = (i % 2) ? 0x8000 : 0;
                h[i] = v;
            }
            for (size_t i = 0; i < cfg.size(); i++) outs.push_back([dev newBufferWithLength:65536 options:MTLResourceStorageModeShared]);
        }

        // bytes one dispatch reads per layer: the codes (29,360,128 per matrix) and records (3,670,016) it loads
        auto layerBytes = [&](const Cfg &c) {
            int m = c.kernel == "ugmem" ? c.segs : 15;
            const double codes = 14336.0 * 4096 / 2, recs = 14336.0 * 16 * 16;
            return ((m & 1) ? codes : 0) + ((m & 2) ? codes : 0) + ((m & 4) ? recs : 0) + ((m & 8) ? recs : 0);
        };
        auto encode = [&](Cfg &c, id<MTLComputeCommandEncoder> e, int i, id<MTLBuffer> out) {
            [e setComputePipelineState:c.p];
            if (c.part == 'A') {
                id<MTLBuffer> b = c.big ? big : kv[i / c.split];
                uint32_t n = c.big ? (uint32_t)(G4 / 16) : KVN / c.split;
                Q qq = { n, (n + c.groups - 1) / c.groups, c.groups, c.mode, c.mult, c.window, (uint32_t)(i % c.split) * n, 0 };
                [e setBuffer:b offset:0 atIndex:0];
                [e setBuffer:sink offset:0 atIndex:1];
                [e setBytes:&qq length:sizeof qq atIndex:2];
            } else {
                [e setBuffer:act offset:0 atIndex:0];
                [e setBuffer:ups[i] offset:0 atIndex:1];
                [e setBuffer:gates[i] offset:0 atIndex:2];
                [e setBuffer:(c.kernel == "ugmem" ? sink : out) offset:0 atIndex:3];
            }
            if (c.tgmem) [e setThreadgroupMemoryLength:c.tgmem atIndex:0];
            [e dispatchThreadgroups:MTLSizeMake(c.groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(c.threads, 1, 1)];
        };
        // equality: every real Part B kernel's layer-0 output against base's
        if (doB) {
            for (size_t k = 0; k < cfg.size(); k++) {
                Cfg &c = cfg[k];
                if (c.part != 'B' || c.kernel == "ugmem" || !c.groups) continue;
                memset(outs[k].contents, 0xFF, 65536);
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                encode(c, e, 0, outs[k]);
                [e endEncoding];
                gpuSeconds(cb);
            }
            int base = -1;
            for (size_t k = 0; k < cfg.size(); k++) if (cfg[k].gen) base = (int)k;
            for (size_t k = 0; k < cfg.size(); k++) {
                Cfg &c = cfg[k];
                if (c.part != 'B' || c.kernel == "ugmem" || !c.groups || base < 0) continue;
                const uint16_t *x = (const uint16_t *)outs[k].contents, *y = (const uint16_t *)outs[base].contents;
                int diff = 0, nan = 0;
                for (int i = 0; i < 14336; i++) { if (x[i] != y[i]) diff++; if ((x[i] & 0x7C00) == 0x7C00) nan++; }
                char s[96]; snprintf(s, sizeof s, "%s (%d of 14336 differ; %d non-finite)", diff ? "DIFFERENT" : "identical", diff, nan);
                c.bits = s;
                printf("bits %-55s %s\n", c.name.c_str(), s);
            }
        }
        fflush(stdout);
        // timing: every configuration once per round, the order rotated per round; 2 warm-up rounds discarded
        size_t nc = cfg.size();
        // One command buffer in flight at a time (buffers committed back to back overlap on the GPU, so their spans are
        // not their own times: b-r60c-INVALID). Part B's buffers hold PASSES passes over the 32 layers (~18 ms of work),
        // so the GPU idles only between buffers and stays at load clocks (one pass, ~4 ms, let it idle ~10-20% of the time).
        for (int r = -2; r < rounds; r++) {
            for (size_t j = 0; j < nc; j++) {
                Cfg &c = cfg[(j + (size_t)(r + 2)) % nc];
                if (!c.groups) continue;
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                int passes = c.part == 'B' ? PASSES : 1;
                int n = c.part == 'A' && c.big ? 1 : 32 * c.split;
                for (int pass = 0; pass < passes; pass++)
                    for (int i = 0; i < n; i++) encode(c, e, i, outs.empty() ? sink : outs[(j + (size_t)(r + 2)) % nc]);
                [e endEncoding];
                double t = gpuSeconds(cb);
                double bytes = passes * (c.part == 'A' ? (c.big ? (double)G4 : 32.0 * KV) : 32.0 * layerBytes(c));
                if (r >= 0) c.gbs.push_back(bytes / t / 1e9);
            }
        }
        printf("\n%-58s | %7s | %7s %7s | %7s %7s | %3s | %s\n", "configuration", "median", "p10", "p90", "min", "max", "n",
               "us per dispatch (median)");
        for (auto &c : cfg) {
            if (!c.groups) continue;
            std::vector<double> v = c.gbs; std::sort(v.begin(), v.end());
            size_t n = v.size();
            double med = n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
            double bytes = c.part == 'A' ? (c.big ? (double)G4 : (double)KV / c.split) : layerBytes(c);
            printf("%-58s | %7.1f | %7.1f %7.1f | %7.1f %7.1f | %3zu | %8.2f%s%s\n", c.name.c_str(), med, v[n / 10], v[(n * 9) / 10],
                   v[0], v[n - 1], n, bytes / med / 1e3, c.bits.empty() ? "" : "  bits ", c.bits.c_str());
        }
    }
    return 0;
}
