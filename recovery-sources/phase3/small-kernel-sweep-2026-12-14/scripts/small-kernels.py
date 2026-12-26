"""Item B (2026-12-14): the small decode kernels in situ, from the shader-timeline traces (rows/*.tsv, shader-rows.py).

A row is a decode row when the nearest decode-only or prefill-only marker kernel (in time) is a decode marker. The
timeline records about one dispatch per pipeline per command buffer (the last one), so per-call durations are exact
while counts are not. Two bases per kernel:
  - recorded duration (the profiler's interval; under-covers a kernel's span, 1.29 us quanta for the small ones);
  - start to dependent start: from the kernel's start to the start of the dispatch that consumes its output, taken
    only where that successor's row is the next row recorded (so the pair is adjacent in the stream). It includes one
    transition (serial drain for ours; a barrier for llama.cpp and MLX).
usage: small-kernels.py ROWS_DIR > report"""
import bisect
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

D = Path(sys.argv[1])
TRACES = {
    'ours 4K (base arm, shipped norm)': 'window-d-2026-12-13_shader-traces_base.tsv',
    'ours 4K (best arm, shipped norm)': 'window-d-2026-12-13_shader-traces_best.tsv',
    'ours 32K (fused arm, shipped norm)': 'trace-32k-2026-12-13_ours.tsv',
    'llama.cpp 4K': 'window-d-2026-12-13_engine-traces_llama.tsv',
    'llama.cpp 32K': 'trace-32k-2026-12-13_llama.tsv',
    'MLX 4K': 'window-d-2026-12-13_engine-traces_mlx.tsv',
    'MLX 32K': 'trace-32k-2026-12-13_mlx.tsv',
}
DECODE = re.compile(r'^(attn_decode_metal_128_\d_1|gemm_q4k_fused_up_gate|gemm_q[46]k_(down|kv)|gemm_q_skinny_h|gemm_qkv_single|'
                    r'kernel_mul_mv_|kernel_flash_attn_ext_vec_f16|affine_qmv_fast|sdpa_vector_2pass_1)')
PREFILL = re.compile(r'^(gemm_f16_h_simdgroup|attn_prefill_metal|quant_unpack_h|cast$|kernel_mul_mm_|kernel_flash_attn_ext_f16|'
                     r'kernel_flash_attn_ext_blk|affine_qmm_t|steel_attention)')
# (kernel, its consumer): the consumer's start minus the kernel's start, where the consumer is the next recorded row
PAIRS = [
    ('rope_f16_h', 'kv_write'), ('kv_write', 'attn_decode_metal_128_4_1'), ('attn_decode_metal_128_4_1', 'attn_decode_metal_reduce_128'),
    ('attn_decode_metal_reduce_128', 'gemm_q_skinny_h'), ('norm_f16_h', 'gemm_q_skinny'), ('sample_gumbel', 'sample_final'),
    ('sample_final', 'embed_h'), ('gemm_q4k_kv', 'gemm_q6k_kv'),
    ('kernel_rope_norm_f32', 'kernel_set_rows_f32_i64_f16'), ('kernel_set_rows_f32_i64_f16', 'kernel_flash_attn_ext_vec_f16_dk128_dv128'),
    ('kernel_flash_attn_ext_vec_f16_dk128_dv128', 'kernel_flash_attn_ext_vec_reduce'),
    ('kernel_rms_norm_mul_f32_4', 'kernel_mul_mv_q4_K_f32'), ('kernel_rms_norm_mul_f32_4', 'kernel_mul_mv_q6_K_f32'),
    ('kernel_bin_fuse_f32_f32_f32_4', 'kernel_rms_norm_mul_f32_4'), ('kernel_swiglu_f32', 'kernel_mul_mv_q4_K_f32'),
    ('kernel_swiglu_f32', 'kernel_mul_mv_q6_K_f32'), ('kernel_get_rows_f32', 'kernel_bin_fuse_f32_f32_f32_4'),
    ('rope_freqs_float16_', 'sdpa_vector_2pass_1_float16_t_128_128_nomask_qnt_nc_nosinks_64_nw'),
    ('rope_single_freqs_float16_', 'sdpa_vector_2pass_1_float16_t_128_128_nomask_qnt_nc_nosinks_64_nw'),
    ('sdpa_vector_2pass_1_float16_t_128_128_nomask_qnt_nc_nosinks_64_nw', 'sdpa_vector_2pass_2_float16_t_128'),
    ('sdpa_vector_2pass_2_float16_t_128', 'affine_qmv_fast_float16_t_gs_64_b_4_hgs_0_batch_0_pr_0_r_4'),
    ('rmsfloat16', 'affine_qmv_fast_float16_t_gs_64_b_4_hgs_0_batch_0_pr_0_r_4'),
    ('vv_Addfloat16', 'rmsfloat16'), ('gg2_copyfloat16float16', 'rope_single_freqs_float16_'),
    ('argmax_float16', 'gather_frontuint32_int32_int_1'),
]


def load(fn):
    rows = []
    for line in open(D / fn):
        s, d, n, _ = line.rstrip('\n').split('\t')
        rows.append((int(s), int(d), re.sub(r' \(\d+\)$', '', n)))
    rows.sort()
    return rows


def q(v, f):
    return v[min(len(v) - 1, int(f * len(v)))]


for title, fn in TRACES.items():
    rows = load(fn)
    marks = [(s, 'd' if DECODE.match(n) else 'p') for s, _, n in rows if DECODE.match(n) or PREFILL.match(n)]
    mt = [m[0] for m in marks]

    def cls(s):
        i = bisect.bisect_left(mt, s)
        c = [j for j in (i - 1, i) if 0 <= j < len(mt)]
        return marks[min(c, key=lambda j: abs(mt[j] - s))][1]
    dec = [r for r in rows if cls(r[0]) == 'd']
    dur = defaultdict(list)
    for s, d, n in dec:
        dur[n].append(d / 1e3)
    pair = defaultdict(list)
    for a, b in zip(dec, dec[1:]):
        if (a[2], b[2]) in PAIRS:
            pair[(a[2], b[2])].append((b[0] - a[0]) / 1e3)
    print(f'## {title}: {len(dec)} decode rows\n')
    print('| Kernel | rows | recorded median | trimmed mean (10%) | p10 | p90 |')
    print('|---|---:|---:|---:|---:|---:|')
    for n, v in sorted(dur.items(), key=lambda kv: st.median(kv[1])):
        if st.median(v) > 60:
            continue
        v.sort()
        k = len(v) // 10 if len(v) > 10 else 0
        print(f'| {n} | {len(v)} | {st.median(v):.2f} | {st.mean(v[k:len(v) - k]):.2f} | {q(v, .1):.2f} | {q(v, .9):.2f} |')
    print('\n| Kernel → consumer (adjacent rows) | pairs | start to start, median | p10 | p90 |')
    print('|---|---:|---:|---:|---:|')
    for (a, b), v in pair.items():
        v.sort()
        print(f'| {a} → {b} | {len(v)} | {st.median(v):.2f} | {q(v, .1):.2f} | {q(v, .9):.2f} |')
    print()
