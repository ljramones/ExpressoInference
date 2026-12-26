// gemv_bench: times llama.cpp's Metal single-row mat-vec (ggml_mul_mat(W, x), x = one f32 row, n = 1)
// on the REAL tensors of a Llama 3.1 8B Q4_K_M GGUF, with cold weights and one GEMV in flight at a time.
//
// Built twice from this one source: against the W3 fork (static ggml, safe math) and stock b12977 (shared ggml).
// See README.md next to this file for the method, the launch parameters and the reduction order.
//
// Output: one JSON line per subject on stdout (and per correctness check with --check). Logs go to stderr.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-metal.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#ifndef GEMV_BUILD_LABEL
#error "compile with -DGEMV_BUILD_LABEL=\"fork\" or \"stock\""
#endif

static const size_t MiB = 1024ull * 1024ull;
static const size_t GiB = 1024ull * MiB;

[[noreturn]] static void die(const char * fmt, const char * a = "", const char * b = "") {
    fprintf(stderr, "gemv_bench: error: ");
    fprintf(stderr, fmt, a, b);
    fprintf(stderr, "\n");
    exit(2);
}

// ---------------------------------------------------------------------------------------------
// log capture: the Metal backend logs each pipeline it compiles at DEBUG level
// ("loaded <name> ... | th_max = N | th_width = M", ggml-metal-device.m:806) and the device name/family at INFO.
// We keep those lines for the JSON and forward non-DEBUG lines to stderr.

static std::map<std::string, std::pair<int, int>> g_pipeline_limits;  // pipeline name -> (th_max, th_width)
static std::vector<std::string> g_device_lines;
static bool g_verbose = false;

static void log_cb(enum ggml_log_level level, const char * text, void *) {
    const char * p = strstr(text, "loaded ");
    if (p && strstr(text, "th_max")) {
        char name[256] = {0};
        int th_max = 0, th_width = 0;
        const char * q = strstr(p, "th_max = ");
        const char * w = strstr(p, "th_width = ");
        if (sscanf(p + 7, "%255s", name) == 1 && q && w) {
            th_max = atoi(q + 9);
            th_width = atoi(w + 11);
            g_pipeline_limits[name] = {th_max, th_width};
        }
    }
    if (strstr(text, "GPU name") || strstr(text, "GPU family") || strstr(text, "simdgroup matrix mul") ||
        strstr(text, "use concurrency") || strstr(text, "use fusion")) {
        std::string s(text);
        while (!s.empty() && (s.back() == '\n' || s.back() == ' ')) s.pop_back();
        g_device_lines.push_back(s);
    }
    if (level != GGML_LOG_LEVEL_DEBUG || g_verbose) {
        fputs(text, stderr);
    }
}

// ---------------------------------------------------------------------------------------------
// model access: metadata through the gguf API (no_alloc), tensor bytes read with pread at
// gguf_get_data_offset + gguf_get_tensor_offset.

struct Model {
    std::string path;
    int fd = -1;
    gguf_context * g = nullptr;
    ggml_context * meta = nullptr;  // tensor shapes/types only
    size_t data_off = 0;

    void open(const std::string & p) {
        path = p;
        struct stat st;
        if (stat(p.c_str(), &st) != 0) die("model file missing: %s (no substitute is used)", p.c_str());
        gguf_init_params ip = { /*no_alloc*/ true, /*ctx*/ &meta };
        g = gguf_init_from_file(p.c_str(), ip);
        if (!g) die("gguf_init_from_file failed: %s", p.c_str());
        data_off = gguf_get_data_offset(g);
        fd = ::open(p.c_str(), O_RDONLY);
        if (fd < 0) die("open failed: %s", p.c_str());
    }
    const ggml_tensor * meta_tensor(const std::string & name) const { return ggml_get_tensor(meta, name.c_str()); }
    void read(const std::string & name, std::vector<uint8_t> & out) const {
        const int64_t id = gguf_find_tensor(g, name.c_str());
        if (id < 0) die("tensor not found: %s", name.c_str());
        const size_t sz = gguf_get_tensor_size(g, id);
        const size_t off = data_off + gguf_get_tensor_offset(g, id);
        out.resize(sz);
        size_t done = 0;
        while (done < sz) {
            ssize_t r = pread(fd, out.data() + done, sz - done, (off_t) (off + done));
            if (r <= 0) die("short read: %s", name.c_str());
            done += (size_t) r;
        }
    }
    int n_layer() const {
        const int64_t k = gguf_find_key(g, "llama.block_count");
        if (k < 0) die("llama.block_count missing");
        return (int) gguf_get_val_u32(g, k);
    }
};

// ---------------------------------------------------------------------------------------------
// subjects

struct Subject {
    const char * name;
    const char * pattern;  // "blk.%d.attn_q.weight" or a plain name
    ggml_type type;        // the type to select (layers of another type are skipped, see `mixed`)
    bool mixed;            // the tensor is mixed-type across layers: select only `type` layers
};

static const Subject SUBJECTS[] = {
    { "attn_q",       "blk.%d.attn_q.weight",      GGML_TYPE_Q4_K, false },
    { "attn_k",       "blk.%d.attn_k.weight",      GGML_TYPE_Q4_K, false },
    { "attn_v_q4k",   "blk.%d.attn_v.weight",      GGML_TYPE_Q4_K, true  },
    { "attn_v_q6k",   "blk.%d.attn_v.weight",      GGML_TYPE_Q6_K, true  },
    { "attn_output",  "blk.%d.attn_output.weight", GGML_TYPE_Q4_K, false },
    { "ffn_gate",     "blk.%d.ffn_gate.weight",    GGML_TYPE_Q4_K, false },
    { "ffn_up",       "blk.%d.ffn_up.weight",      GGML_TYPE_Q4_K, false },
    { "ffn_down_q4k", "blk.%d.ffn_down.weight",    GGML_TYPE_Q4_K, true  },
    { "ffn_down_q6k", "blk.%d.ffn_down.weight",    GGML_TYPE_Q6_K, true  },
    { "output",       "output.weight",             GGML_TYPE_Q6_K, false },
};

static std::vector<std::string> subject_tensors(const Model & m, const Subject & s) {
    std::vector<std::string> names;
    if (!strstr(s.pattern, "%d")) {
        const ggml_tensor * t = m.meta_tensor(s.pattern);
        if (!t) die("tensor not found: %s", s.pattern);
        if (t->type != s.type) die("%s: unexpected type %s", s.pattern, ggml_type_name(t->type));
        names.push_back(s.pattern);
        return names;
    }
    const int nl = m.n_layer();
    for (int il = 0; il < nl; il++) {
        char buf[128];
        snprintf(buf, sizeof(buf), s.pattern, il);
        const ggml_tensor * t = m.meta_tensor(buf);
        if (!t) die("tensor not found: %s", buf);
        if (t->type != s.type) {
            if (s.mixed) continue;
            die("%s: unexpected type %s (expected uniform)", buf, ggml_type_name(t->type));
        }
        names.push_back(buf);
    }
    if (names.empty()) die("%s: no layers of the requested type", s.name);
    return names;
}

// ---------------------------------------------------------------------------------------------
// launch parameters, mirrored from b12977 host code (both trees are identical here):
//  - path choice, ggml-metal-ops.cpp:2824-3005: n = 1 is below the MMA minimum (ggml-metal-common.cpp:122-156,
//    Q4_K needs n >= 3, Q6_K n >= 2), below mul_mv_ext's n >= 4 for K-quants (ops.cpp:2876-2882) and below
//    mul_mm's n > 8 (common.cpp:35-42), so it goes to ggml_metal_op_mul_mat_mv (ops.cpp:2707).
//  - nsg/nr0: ggml-metal-device.cpp:1152-1166 -> N_SG_Q4_K = N_R0_Q4_K = N_SG_Q6_K = N_R0_Q6_K = 2
//    (ggml-metal-impl.h:63-70); nr1 = 1; smem = 0. No tuning table is consulted for mul_mv.
//  - grid: ops.cpp:2766 -> threadgroups ((ne01 + nr0*nsg - 1)/(nr0*nsg), (ne11 + nr1 - 1)/nr1, ne12*ne13),
//    threads per threadgroup (32, nsg, 1).

struct Launch {
    std::string kernel, pipeline;
    int nsg, nr0, nr1;
    int64_t tg[3];
    int thr[3];
};

static Launch launch_for(ggml_type t, int64_t ne01, int64_t ne11) {
    Launch L;
    L.nsg = 2;
    L.nr0 = 2;
    L.nr1 = 1;
    L.kernel = std::string("kernel_mul_mv_") + ggml_type_name(t) + "_f32";
    L.pipeline = L.kernel + "_nsg=2_ne12=1_r2=1_r3=1_split=0";
    L.tg[0] = (ne01 + L.nr0 * L.nsg - 1) / (L.nr0 * L.nsg);
    L.tg[1] = (ne11 + L.nr1 - 1) / L.nr1;
    L.tg[2] = 1;
    L.thr[0] = 32;
    L.thr[1] = L.nsg;
    L.thr[2] = 1;
    return L;
}

// ---------------------------------------------------------------------------------------------

struct Opts {
    std::string model;
    std::vector<std::string> subjects;
    size_t min_distinct = 256 * MiB;      // distinct weight bytes cycled per subject (cold)
    size_t target_bytes = 32 * GiB;       // weight bytes read per measurement (sets the call count, ~80 ms)
    int max_repeats = 8;
    double tol = 0.01;
    bool check = false;
    bool check_only = false;
    bool concurrent = false;              // leave Metal concurrency on (NOT the cold method; for diagnosis only)
};

static void fill_x(std::vector<float> & x, uint32_t seed) {
    uint32_t s = seed * 2654435761u + 12345u;
    for (auto & v : x) {
        s = s * 1664525u + 1013904223u;
        // roughly N(0,1)-scaled values, like an rms-normed activation
        v = ((float) ((s >> 8) & 0xFFFF) / 65536.0f - 0.5f) * 3.4f;
    }
}

static std::string json_escape(const std::string & s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += c; }
        else if ((unsigned char) c < 0x20) { o += ' '; }
        else o += c;
    }
    return o;
}

static std::string device_json() {
    std::string o = "[";
    for (size_t i = 0; i < g_device_lines.size(); i++) {
        if (i) o += ",";
        o += "\"" + json_escape(g_device_lines[i]) + "\"";
    }
    return o + "]";
}

static void run_subject(const Model & m, ggml_backend_t be, const Subject & s, const Opts & o) {
    const std::vector<std::string> names = subject_tensors(m, s);
    const ggml_tensor * t0 = m.meta_tensor(names[0]);
    const int64_t K = t0->ne[0], M = t0->ne[1];
    const size_t wbytes = ggml_nbytes(t0);
    const size_t L = names.size();
    const size_t set_bytes = L * wbytes;
    const size_t copies = std::max<size_t>(1, (o.min_distinct + set_bytes - 1) / set_bytes);
    const size_t distinct = copies * set_bytes;
    const size_t per_cycle = copies * L;
    const size_t cycles = std::max<size_t>(1, (o.target_bytes + distinct - 1) / distinct);
    const size_t n_calls = cycles * per_cycle;

    for (const auto & n : names) {
        const ggml_tensor * t = m.meta_tensor(n);
        if (t->ne[0] != K || t->ne[1] != M || t->ne[2] != 1 || t->ne[3] != 1) die("shape mismatch in %s", n.c_str());
    }

    fprintf(stderr, "[%s] %s: %s %" PRId64 "x%" PRId64 ", %zu layers x %zu copies = %.1f MiB distinct, %zu calls/measurement\n",
            GEMV_BUILD_LABEL, s.name, ggml_type_name(s.type), M, K, L, copies, distinct / (double) MiB, n_calls);

    // weights: copies x layers, real bytes
    ggml_init_params wp = { ggml_tensor_overhead() * (per_cycle + 8), nullptr, true };
    ggml_context * cw = ggml_init(wp);
    std::vector<ggml_tensor *> W(per_cycle);
    for (size_t i = 0; i < per_cycle; i++) W[i] = ggml_new_tensor_2d(cw, s.type, K, M);
    ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors(cw, be);
    if (!bw) die("weight allocation failed for %s", s.name);
    ggml_backend_buffer_set_usage(bw, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    {
        std::vector<uint8_t> host;
        for (size_t l = 0; l < L; l++) {
            m.read(names[l], host);
            if (host.size() != wbytes) die("size mismatch in %s", names[l].c_str());
            for (size_t c = 0; c < copies; c++) ggml_backend_tensor_set(W[c * L + l], host.data(), 0, wbytes);
        }
    }

    // graph: x (K x 1, f32) and one output per (copy, layer); later cycles re-add the same nodes
    const size_t graph_size = n_calls + per_cycle + 16;
    ggml_init_params gp = { ggml_tensor_overhead() * (per_cycle + 8) + ggml_graph_overhead_custom(graph_size, false), nullptr, true };
    ggml_context * cg = ggml_init(gp);
    ggml_tensor * x = ggml_new_tensor_2d(cg, GGML_TYPE_F32, K, 1);
    std::vector<ggml_tensor *> outs(per_cycle);
    for (size_t i = 0; i < per_cycle; i++) outs[i] = ggml_mul_mat(cg, W[i], x);
    ggml_cgraph * gf = ggml_new_graph_custom(cg, graph_size, false);
    for (size_t cyc = 0; cyc < cycles; cyc++) {
        for (size_t i = 0; i < per_cycle; i++) {
            if (cyc == 0) ggml_build_forward_expand(gf, outs[i]);
            else ggml_graph_add_node(gf, outs[i]);
        }
    }
    if ((size_t) ggml_graph_n_nodes(gf) != n_calls) die("graph node count mismatch");
    ggml_backend_buffer_t bg = ggml_backend_alloc_ctx_tensors(cg, be);
    if (!bg) die("graph allocation failed for %s", s.name);
    {
        std::vector<float> xv(K);
        fill_x(xv, 1);
        ggml_backend_tensor_set(x, xv.data(), 0, K * sizeof(float));
    }

    // One measurement = one graph of n_calls GEMVs: wall time from submit to completion, per call.
    // With the default n_cb = 1, ggml-metal encodes the graph in 256-node command buffers and commits each one
    // as soon as it is encoded (ggml-metal-context.m:569-604), so the GPU runs while the CPU encodes; the async
    // call returns when the last chunk is committed. encode_frac = that time / total: near 1 would mean the GPU
    // was waiting on CPU encoding (then the result is an encode rate, not a kernel time; flagged in the JSON).
    double last_encode_frac = 0;
    auto measure = [&]() -> double {
        const auto t0 = std::chrono::steady_clock::now();
        if (ggml_backend_graph_compute_async(be, gf) != GGML_STATUS_SUCCESS) die("graph compute failed");
        const auto t1 = std::chrono::steady_clock::now();
        ggml_backend_synchronize(be);
        const auto t2 = std::chrono::steady_clock::now();
        const double total = std::chrono::duration<double, std::micro>(t2 - t0).count();
        last_encode_frac = std::chrono::duration<double, std::micro>(t1 - t0).count() / total;
        return total / (double) n_calls;
    };

    // warm-up: pipeline compile, residency, first touch. Not counted.
    measure();

    std::vector<double> ms, efs;
    bool settled = false;
    for (int r = 0; r < o.max_repeats; r++) {
        ms.push_back(measure());
        efs.push_back(last_encode_frac);
        if (ms.size() >= 2) {
            const double a = ms[ms.size() - 2], b = ms.back();
            if (std::fabs(a - b) / (0.5 * (a + b)) <= o.tol) { settled = true; break; }
        }
    }
    const double us = ms.size() >= 2 ? 0.5 * (ms[ms.size() - 2] + ms.back()) : ms.back();
    const double gbps = (double) wbytes / (us * 1e-6) / 1e9;

    const Launch la = launch_for(s.type, M, 1);
    int th_max = -1, th_width = -1;
    auto it = g_pipeline_limits.find(la.pipeline);
    if (it != g_pipeline_limits.end()) { th_max = it->second.first; th_width = it->second.second; }

    std::string mlist = "[", elist = "[";
    double ef_max = 0;
    for (size_t i = 0; i < ms.size(); i++) {
        char b[32];
        snprintf(b, sizeof(b), "%s%.4f", i ? "," : "", ms[i]);
        mlist += b;
        snprintf(b, sizeof(b), "%s%.3f", i ? "," : "", efs[i]);
        elist += b;
        ef_max = std::max(ef_max, efs[i]);
    }
    mlist += "]";
    elist += "]";

    printf("{\"subject\":\"%s\",\"type\":\"%s\",\"rows\":%" PRId64 ",\"cols\":%" PRId64 ",\"shape\":\"%" PRId64 "x%" PRId64 "\","
           "\"bytes_per_call\":%zu,\"us_per_call\":%.4f,\"gbps\":%.2f,\"repeats\":%zu,\"settled\":%s,\"build\":\"%s\","
           "\"layers\":%zu,\"copies\":%zu,\"distinct_bytes\":%zu,\"calls_per_measurement\":%zu,\"cycles\":%zu,"
           "\"measurements_us\":%s,\"encode_frac\":%s,\"encode_bound\":%s,\"serialized\":%s,"
           "\"launch\":{\"path\":\"mul_mv\",\"kernel\":\"%s\",\"pipeline\":\"%s\",\"nsg\":%d,\"nr0\":%d,\"nr1\":%d,"
           "\"rows_per_threadgroup\":%d,\"threadgroups\":[%" PRId64 ",%" PRId64 ",%" PRId64 "],\"threads_per_threadgroup\":[%d,%d,%d],"
           "\"smem\":0,\"th_max\":%d,\"th_width\":%d}}\n",
           s.name, ggml_type_name(s.type), M, K, M, K, wbytes, us, gbps, ms.size(), settled ? "true" : "false", GEMV_BUILD_LABEL,
           L, copies, distinct, n_calls, cycles, mlist.c_str(), elist.c_str(), ef_max > 0.9 ? "true" : "false",
           o.concurrent ? "false" : "true",
           la.kernel.c_str(), la.pipeline.c_str(), la.nsg, la.nr0, la.nr1, la.nr0 * la.nsg, la.tg[0], la.tg[1], la.tg[2],
           la.thr[0], la.thr[1], la.thr[2], th_max, th_width);
    fflush(stdout);

    ggml_backend_buffer_free(bg);
    ggml_free(cg);
    ggml_backend_buffer_free(bw);
    ggml_free(cw);
}

// Metal vs ggml CPU backend on one real tensor (a sanity check, not a bit test: the CPU path
// quantizes x to Q8_K before its dot products, so ~1e-3 relative differences are expected).
static std::vector<float> one_gemv(ggml_backend_t be, ggml_type type, int64_t K, int64_t M,
                                   const std::vector<uint8_t> & w, const std::vector<float> & xv) {
    ggml_init_params ip = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true };
    ggml_context * c = ggml_init(ip);
    ggml_tensor * W = ggml_new_tensor_2d(c, type, K, M);
    ggml_tensor * x = ggml_new_tensor_2d(c, GGML_TYPE_F32, K, 1);
    ggml_tensor * y = ggml_mul_mat(c, W, x);
    ggml_cgraph * gf = ggml_new_graph(c);
    ggml_build_forward_expand(gf, y);
    ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors(c, be);
    ggml_backend_tensor_set(W, w.data(), 0, w.size());
    ggml_backend_tensor_set(x, xv.data(), 0, K * sizeof(float));
    if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) die("check compute failed");
    std::vector<float> out(M);
    ggml_backend_tensor_get(y, out.data(), 0, M * sizeof(float));
    ggml_backend_buffer_free(b);
    ggml_free(c);
    return out;
}

// difference statistics of `a` against reference `r`: max |a-r|, max |a-r| / max|r|, and the largest
// per-element relative difference with the denominator floored at 1% of max|r| (outputs near zero would
// otherwise dominate a relative metric)
struct Diff { double max_abs = 0, max_abs_over_max_ref = 0, max_rel = 0, max_ref = 0; int64_t nonfinite = 0; };

static Diff diff_of(const std::vector<float> & a, const std::vector<double> & r) {
    Diff d;
    for (size_t i = 0; i < r.size(); i++) d.max_ref = std::max(d.max_ref, std::fabs(r[i]));
    const double floor_ = std::max(1e-2 * d.max_ref, 1e-30);
    for (size_t i = 0; i < r.size(); i++) {
        if (!std::isfinite(a[i]) || !std::isfinite(r[i])) { d.nonfinite++; continue; }
        const double e = std::fabs((double) a[i] - r[i]);
        d.max_abs = std::max(d.max_abs, e);
        d.max_rel = std::max(d.max_rel, e / std::max(std::fabs(r[i]), floor_));
    }
    d.max_abs_over_max_ref = d.max_ref > 0 ? d.max_abs / d.max_ref : 0.0;
    return d;
}

static std::string diff_json(const Diff & d) {
    char b[256];
    snprintf(b, sizeof(b), "{\"max_abs_diff\":%.6g,\"max_rel_diff\":%.6g,\"max_abs_diff_over_max_abs_ref\":%.6g,\"max_abs_ref\":%.6g,\"nonfinite\":%" PRId64 "}",
             d.max_abs, d.max_rel, d.max_abs_over_max_ref, d.max_ref, d.nonfinite);
    return b;
}

// Two references for the Metal result:
//  - fp64: the tensor dequantized with ggml's own to_float (ggml-quants.c), dot products in double: the exact
//    value up to the fp32 dequantization; Metal should sit within a few fp32 ulps of the row magnitude.
//  - ggml-cpu: the CPU backend's mul_mat, which quantizes x to Q8_K first (ggml-cpu.c:323, 339), so ~1e-3 of
//    the output range is expected there.
static void run_check(const Model & m, ggml_backend_t be, ggml_backend_t cpu, const char * name) {
    const ggml_tensor * t = m.meta_tensor(name);
    if (!t) die("tensor not found: %s", name);
    const int64_t K = t->ne[0], M = t->ne[1];
    std::vector<uint8_t> w;
    m.read(name, w);
    std::vector<float> xv(K);
    fill_x(xv, 7);
    const std::vector<float> g = one_gemv(be, t->type, K, M, w, xv);
    const std::vector<float> c = one_gemv(cpu, t->type, K, M, w, xv);

    const ggml_type_traits * tt = ggml_get_type_traits(t->type);
    if (!tt || !tt->to_float) die("no to_float for %s", ggml_type_name(t->type));
    const size_t row_bytes = ggml_row_size(t->type, K);
    if (row_bytes * (size_t) M != w.size()) die("row size mismatch in %s", name);
    std::vector<float> wrow(K);
    std::vector<double> ref(M);
    for (int64_t i = 0; i < M; i++) {
        tt->to_float(w.data() + (size_t) i * row_bytes, wrow.data(), K);
        double s = 0;
        for (int64_t k = 0; k < K; k++) s += (double) wrow[k] * (double) xv[k];
        ref[i] = s;
    }
    std::vector<double> cref(c.begin(), c.end());

    const Diff d64 = diff_of(g, ref), dcpu = diff_of(g, cref), dcpu64 = diff_of(c, ref);
    printf("{\"check\":\"%s\",\"type\":\"%s\",\"shape\":\"%" PRId64 "x%" PRId64 "\",\"build\":\"%s\","
           "\"metal_vs_fp64\":%s,\"metal_vs_ggml_cpu\":%s,\"ggml_cpu_vs_fp64\":%s}\n",
           name, ggml_type_name(t->type), M, K, GEMV_BUILD_LABEL,
           diff_json(d64).c_str(), diff_json(dcpu).c_str(), diff_json(dcpu64).c_str());
    fflush(stdout);
}

static void usage() {
    fprintf(stderr,
            "usage: gemv_bench --model PATH [--subjects a,b,...] [--check] [--check-only]\n"
            "                  [--min-distinct-mib N (256)] [--target-gib N (32)] [--max-repeats N (8)] [--tol F (0.01)]\n"
            "                  [--concurrent] [--verbose]\n"
            "subjects: attn_q attn_k attn_v_q4k attn_v_q6k attn_output ffn_gate ffn_up ffn_down_q4k ffn_down_q6k output\n");
    exit(2);
}

int main(int argc, char ** argv) {
    Opts o;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) usage(); return argv[++i]; };
        if (a == "--model") o.model = next();
        else if (a == "--subjects") {
            std::string v = next();
            size_t p = 0;
            while (p <= v.size()) {
                size_t q = v.find(',', p);
                if (q == std::string::npos) q = v.size();
                if (q > p) o.subjects.push_back(v.substr(p, q - p));
                p = q + 1;
            }
        }
        else if (a == "--check") o.check = true;
        else if (a == "--check-only") { o.check = true; o.check_only = true; }
        else if (a == "--min-distinct-mib") o.min_distinct = (size_t) atoll(next().c_str()) * MiB;
        else if (a == "--target-gib") o.target_bytes = (size_t) (atof(next().c_str()) * (double) GiB);
        else if (a == "--max-repeats") o.max_repeats = atoi(next().c_str());
        else if (a == "--tol") o.tol = atof(next().c_str());
        else if (a == "--concurrent") o.concurrent = true;
        else if (a == "--verbose") g_verbose = true;
        else usage();
    }
    if (o.model.empty()) usage();
    if (o.max_repeats < 2) o.max_repeats = 2;

    // One GEMV in flight: GGML_METAL_CONCURRENCY_DISABLE makes ggml-metal use a serial compute encoder
    // (ggml-metal-context.m:142, ggml-metal-device.m:845-849), so each dispatch starts after the previous one ends.
    if (!o.concurrent) setenv("GGML_METAL_CONCURRENCY_DISABLE", "1", 1);
    else unsetenv("GGML_METAL_CONCURRENCY_DISABLE");

    ggml_log_set(log_cb, nullptr);

    Model m;
    m.open(o.model);

    ggml_backend_t be = ggml_backend_metal_init();
    if (!be) die("ggml_backend_metal_init failed");
    fprintf(stderr, "[%s] backend %s, device %s\n", GEMV_BUILD_LABEL, ggml_backend_name(be),
            ggml_backend_dev_description(ggml_backend_get_device(be)));
    printf("{\"build\":\"%s\",\"model\":\"%s\",\"device\":%s,\"concurrency_disabled\":%s,\"min_distinct_bytes\":%zu,\"target_bytes\":%zu,"
           "\"max_repeats\":%d,\"tol\":%g}\n",
           GEMV_BUILD_LABEL, json_escape(o.model).c_str(), device_json().c_str(), getenv("GGML_METAL_CONCURRENCY_DISABLE") ? "true" : "false",
           o.min_distinct, o.target_bytes, o.max_repeats, o.tol);
    fflush(stdout);

    if (o.check) {
        ggml_backend_t cpu = ggml_backend_cpu_init();
        if (!cpu) die("ggml_backend_cpu_init failed");
        ggml_backend_cpu_set_n_threads(cpu, 8);
        run_check(m, be, cpu, "blk.0.attn_q.weight");  // Q4_K
        // first Q6_K ffn_down layer
        for (int il = 0; il < m.n_layer(); il++) {
            char buf[64];
            snprintf(buf, sizeof(buf), "blk.%d.ffn_down.weight", il);
            const ggml_tensor * t = m.meta_tensor(buf);
            if (t && t->type == GGML_TYPE_Q6_K) { run_check(m, be, cpu, buf); break; }
        }
        ggml_backend_free(cpu);
    }

    if (!o.check_only) {
        std::vector<const Subject *> todo;
        if (o.subjects.empty()) {
            for (const auto & s : SUBJECTS) todo.push_back(&s);
        } else {
            for (const auto & n : o.subjects) {
                const Subject * f = nullptr;
                for (const auto & s : SUBJECTS) if (n == s.name) f = &s;
                if (!f) die("unknown subject %s", n.c_str());
                todo.push_back(f);
            }
        }
        for (const Subject * s : todo) run_subject(m, be, *s, o);
    }

    ggml_backend_free(be);
    gguf_free(m.g);
    ggml_free(m.meta);
    close(m.fd);
    return 0;
}
