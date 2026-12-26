"""Phase 2a W3: writes DynamisMLKernels' C2.5 default-mode prefill kernel source (src/main/metal/attn_prefill_metal.metal)
from MLX's steel attention (MIT, ml-explore/mlx v0.32.5, commit cfc675e9e59cb6ee29a647cf8fe87ef844eff879), applying the
adaptations as checked edits, so each change against MLX is reviewable here (Larry's W3 anchor decision and D5 amended,
2026-12-10).

usage: make_prefill_source.py MLX_SRC OUT_FILE
"""
import re
import sys
from pathlib import Path

src, out = Path(sys.argv[1]), Path(sys.argv[2])
K = src / 'mlx/backend/metal/kernels'
seen = set()


def expand(rel, skip=()):
    if rel in seen or rel in skip:
        return ''
    seen.add(rel)
    text = []
    for line in (src / rel).read_text().splitlines():
        m = re.match(r'\s*#include\s+"(mlx/[^"]+)"', line)
        if m:
            text.append(expand(m[1], skip))
        elif re.match(r'\s*#pragma\s+once', line) or line.startswith('// Copyright'):
            continue
        else:
            text.append(line)
    return '\n'.join(text)


def edit(text, a, b, count=1):
    assert text.count(a) == count, (count, text.count(a), a[:100])
    return text.replace(a, b)


# The steel headers the kernel needs (utils.h's bf16 / complex / logging are left out; METAL_FUNC and Limits are below).
headers = '\n'.join(expand(f'mlx/backend/metal/kernels/steel/{h}', skip=('mlx/backend/metal/kernels/utils.h',))
                    for h in ('defines.h', 'utils/integral_constant.h', 'utils/type_traits.h', 'utils.h', 'attn/params.h',
                              'attn/loader.h', 'attn/mma.h', 'attn/transforms.h'))

kernel_file = (K / 'steel/attn/kernels/steel_attention.h').read_text()
start = kernel_file.index('constant bool align_Q [[function_constant(200)]];')
end = kernel_file.index('///////////////////////////////////////////////////////////////////////////////\n// Split KV attention kernel')
kernel = kernel_file[start:end]

# Function constants -> per-entry compile-time constants; causal on, no array mask, sinks or logsumexp.
kernel = edit(kernel, '''constant bool align_Q [[function_constant(200)]];
constant bool align_K [[function_constant(201)]];''', '''constant constexpr bool align_Q = W3_ALIGN_Q;
constant constexpr bool align_K = W3_ALIGN_K;''')
for name, value in (('has_mask', 'false'), ('do_causal', 'true'), ('has_sinks', 'false'), ('save_lse', 'false')):
    kernel = re.sub(rf'constant bool {name} \[\[function_constant\(\d+\)\]\];', f'constant constexpr bool {name} = {value};', kernel)
kernel = edit(kernel, '''constant int window_size [[function_constant(304)]];
constant bool has_window = window_size > 0;''', '''constant constexpr bool has_window = W3_WINDOW;   // the window itself is pp.window''')

# Signature: K and V are the layer's paged pools, the page table at 4, our parameters at 5 (DynamisGPU's slot).
kernel = edit(kernel, '''    const device T* Q [[buffer(0)]],
    const device T* K [[buffer(1)]],
    const device T* V [[buffer(2)]],
    device T* O [[buffer(3)]],
    const constant AttnParams* params [[buffer(4)]],
    const constant AttnMaskParams* mask_params [[buffer(5), function_constant(has_mask)]],
    const device MaskType* mask [[buffer(6), function_constant(has_mask)]],
    const device T* sinks [[buffer(7), function_constant(has_sinks)]],
    device float* lse [[buffer(8), function_constant(save_lse)]],''', '''    const device T* Q [[buffer(0)]],
    const device T* K [[buffer(1)]],
    const device T* V [[buffer(2)]],
    device T* O [[buffer(3)]],
    const device uint* table [[buffer(4)]],
    constant PrefillParams& pp [[buffer(5)]],''')
kernel = edit(kernel, '''  // Pacifying compiler
  (void)lid;
''', '''  // Pacifying compiler
  (void)lid;

  // Phase 2a W3: MLX's parameters derived from ours; the array-mask, sink and logsumexp inputs are absent.
  const AttnParams params_ = prefill_params(pp, BQ, BK, BD);
  const thread AttnParams* params = &params_;
  const constant AttnMaskParams* mask_params = nullptr;
  const device MaskType* mask = nullptr;
  const device T* sinks = nullptr;
  device float* lse = nullptr;
  const int window_size = int(pp.window);
  (void)mask_params; (void)mask; (void)sinks; (void)lse;
''')
# K and V are found per key block through the page table, not by strides from a contiguous base.
kernel = edit(kernel, '''  ulong kv_head_idx = int(tid.y) / params->gqa_factor;
  K += tidl.z * params->K_strides[0] + // Batch
      kv_head_idx * params->K_strides[1]; // Head

  V += tidl.z * params->V_strides[0] + // Batch
      kv_head_idx * params->V_strides[1]; // Head
''', '''  ulong kv_head_idx = int(tid.y) / params->gqa_factor;
''')
kernel = edit(kernel, '''    // Move the K and V pointers to the first key block
    K += kb_start * BK * params->K_strides[2];
    V += kb_start * BK * params->V_strides[2];
''', '''    // (Phase 2a W3: the loop finds each key block's page, from kb_start on)
''')
kernel = edit(kernel, '''  for (int kb = kb_start; kb < kb_lim; kb++) {
''', '''  for (int kb = kb_start; kb < kb_lim; kb++) {
    // Phase 2a W3, paging: key block kb (BK keys) lies within one page (pageSize % BK == 0), so one page-table
    // lookup per block places both loaders at its rows: page table[kb*BK / pageSize], KV head kv_head_idx.
    {
      const int key0 = kb * BK;
      const ulong row0 = (ulong(table[key0 / int(pp.pageSize)]) * pp.kvHeads + kv_head_idx) * pp.pageSize +
          ulong(key0 % int(pp.pageSize));
      loader_k.src = K + row0 * BD + loader_k.bi * BD + loader_k.bj;
      loader_v.src = V + row0 * BV + loader_v.bi * BV + loader_v.bj;
    }
''')
# D5 amended: the precise hardware exp2 in default-mode prefill, never fast::exp2.
n = kernel.count('fast::exp2(')
assert n >= 2, n
kernel = kernel.replace('fast::exp2(', 'metal::precise::exp2(')
exp_op = kernel_file[kernel_file.index('struct ExpSubOp'):kernel_file.index('struct DivOp')] if 'struct ExpSubOp' not in kernel else ''
assert 'fast::exp2' not in kernel

notice = '''// C2.5 default-mode prefill attention (Phase 2a W3): MLX's steel attention kernel, adapted.
//
// Derived from MLX (https://github.com/ml-explore/mlx), mlx/backend/metal/kernels/steel/attn/ at v0.32.5,
// commit cfc675e9e59cb6ee29a647cf8fe87ef844eff879, used under the MIT License:
//
//   Copyright © 2023 Apple Inc.
//
//   Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
//   documentation files (the "Software"), to deal in the Software without restriction, including without limitation
//   the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
//   permit persons to whom the Software is furnished to do so, subject to the following conditions:
//
//   The above copyright notice and this permission notice shall be included in all copies or substantial portions of
//   the Software.
//
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
//   THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
//   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
//   TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
//   SOFTWARE.
//
// Generated by split-work's make_prefill_source.py from MLX's sources; the changes, each a checked edit there:
// - Only the steel attention headers are included; METAL_FUNC and Limits are defined here.
// - Function constants become per-entry constants (W3_ALIGN_Q, W3_ALIGN_K, W3_WINDOW); causal always on; no array mask,
//   attention sinks or logsumexp output.
// - Parameters: a 28-byte PrefillParams (DynamisGPU's parameter block) from which MLX's AttnParams is derived; Q and O
//   are head-major [heads][queries][D] FP16.
// - Paging: K and V are the layer's pools [pages][kvHeads][pageSize][D]; each key block finds its page through the
//   sequence's page table (one lookup per block).
// - D5 amended (Larry, 2026-12-10): the precise exp2 (metal::precise::exp2) in place of fast::exp2.
// Compiled by DynamisGPU at run time with safe math, precise functions and fp contraction off.
//
// Conformance (C2.5 default): same-device repeatability, row invariance and the same-chunking contract (C2.6) bit for
// bit; across devices and against the CPU reference within a tolerance (D1).
'''
prelude = '''#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

#ifndef METAL_FUNC
#define METAL_FUNC inline __attribute__((always_inline))
#endif
#define W3_STR_(x) #x
#define W3_STR(x) W3_STR_(x)

template <typename U> struct Limits;
template <> struct Limits<float> {
  static constexpr constant float finite_min = -metal::numeric_limits<float>::max();
  static constexpr constant float finite_max = metal::numeric_limits<float>::max();
};
template <> struct Limits<half> {
  static constexpr constant half finite_min = -metal::numeric_limits<half>::max();
  static constexpr constant half finite_max = metal::numeric_limits<half>::max();
};
'''
ours = '''
using namespace mlx::steel;

/** C2.5 prefill parameters (Phase 2a W3): the rows are the last `queries` of `keys` positions; window 0: none. */
struct PrefillParams {
  uint heads;
  uint kvHeads;
  uint queries;
  uint keys;
  float scale;
  uint pageSize;
  uint window;
};

/** MLX's AttnParams for head-major Q and O ([heads][queries][D]); K and V strides are rows of D (paging finds blocks). */
METAL_FUNC AttnParams prefill_params(constant PrefillParams& p, int bq, int bk, int bd) {
  AttnParams a;
  a.B = 1;
  a.H = int(p.heads);
  a.D = bd;
  a.qL = int(p.queries);
  a.kL = int(p.keys);
  a.gqa_factor = int(p.heads / p.kvHeads);
  a.scale = p.scale;
  a.NQ = (a.qL + bq - 1) / bq;
  a.NK = (a.kL + bk - 1) / bk;
  a.NQ_aligned = a.qL / bq;
  a.NK_aligned = a.kL / bk;
  a.qL_rem = a.qL - a.NQ_aligned * bq;
  a.kL_rem = a.kL - a.NK_aligned * bk;
  a.qL_off = a.kL - a.qL;
  a.Q_strides[0] = int64_t(a.H) * a.qL * bd; a.Q_strides[1] = int64_t(a.qL) * bd; a.Q_strides[2] = bd;
  a.K_strides[0] = 0; a.K_strides[1] = 0; a.K_strides[2] = bd;
  a.V_strides[0] = 0; a.V_strides[1] = 0; a.V_strides[2] = bd;
  a.O_strides[0] = a.Q_strides[0]; a.O_strides[1] = a.Q_strides[1]; a.O_strides[2] = bd;
  return a;
}
'''
# The helper ops (ExpSubOp etc.) sit before the kernel in steel_attention.h; take them from the header with the exp swap.
ops = kernel_file[kernel_file.index('using namespace mlx::steel;') + len('using namespace mlx::steel;'):start]
ops = ops.replace('fast::exp2(', 'metal::precise::exp2(')
assert 'fast::exp2' not in ops
# The window is a run-time parameter here, so the masking helper takes it as an argument.
kernel = edit(kernel, 'METAL_FUNC bool window_masked(int r, int c) {', 'METAL_FUNC bool window_masked(int r, int c, int window_size) {')
n = kernel.count('window_masked(row_pos, (col_pos + jj))')
assert n >= 1, n
kernel = kernel.replace('window_masked(row_pos, (col_pos + jj))', 'window_masked(row_pos, (col_pos + jj), window_size)')
inst = '''
template [[host_name(W3_STR(ENTRY))]] [[kernel]] decltype(attention<half, 32, W3_BK, W3_DK, W3_DK, 4, W3_WN, half, float>)
    attention<half, 32, W3_BK, W3_DK, W3_DK, 4, W3_WN, half, float>;
'''
text = notice + prelude + headers + ours + ops + kernel + inst
text = re.sub(r'\n{3,}', '\n\n', text)
out.write_text(text)
print(out, len(text.splitlines()), 'lines')
