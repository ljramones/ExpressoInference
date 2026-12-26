// norm_bench: times llama.cpp's Metal RMS norm as its decode graph runs it, on one f32 row of 4096:
// ggml_rms_norm(x, eps) then ggml_mul(norm, w), x [4096, 1] f32, w [4096] f32 (llama's attn_norm / ffn_norm weight).
// With fusion on (the default) ggml-metal runs the pair as one kernel_rms_norm_mul_f32_4 dispatch (fusion table entry
// GGML_METAL_FUSION_NORM_MUL, ops RMS_NORM + MUL); with --no-fusion (GGML_METAL_FUSION_DISABLE) as kernel_rms_norm_f32_4
// and a separate MUL. Timed as chains of N dependent steps x_{i+1} = mul(rms_norm(x_i), w), so each norm waits for the
// one before it (ggml-metal puts a memory barrier between dependent nodes), as decode's norms wait for their producers.
//
// Built twice from this one source: against the W3 fork (static ggml, safe math) and stock b12977 (shared ggml).
// See README.md in the parent directory for the method.
//
// Output: JSON lines on stdout (header, one per chain length, a marginal line, the fusion stats); logs on stderr.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-metal.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

#ifndef NORM_BUILD_LABEL
#error "compile with -DNORM_BUILD_LABEL=\"fork\" or \"stock\""
#endif

static const int64_t D = 4096;
static const float EPS = 1e-5f;   // Llama 3.1 8B's f_norm_rms_eps

[[noreturn]] static void die(const char * fmt, const char * a = "") {
    fprintf(stderr, "norm_bench: error: ");
    fprintf(stderr, fmt, a);
    fprintf(stderr, "\n");
    exit(2);
}

// ---------------------------------------------------------------------------------------------
// log capture: pipelines loaded (ggml-metal-device.m:806, DEBUG: "loaded <name> ... | th_max = N | th_width = M"),
// the device lines (INFO), and the fusion stats ggml-metal prints when the backend is freed with
// GGML_METAL_FUSION_DEBUG >= 1 (ggml-metal-context.m:223-235: "- RMS_NORM+MUL: <count>").

static std::map<std::string, std::pair<int, int>> g_pipelines;   // name -> (th_max, th_width)
static std::vector<std::string> g_device_lines;
static std::map<std::string, uint64_t> g_fusion_stats;
static bool g_in_fusion_stats = false;
static bool g_verbose = false;

static void log_cb(enum ggml_log_level level, const char * text, void *) {
    const char * p = strstr(text, "loaded ");
    if (p && strstr(text, "th_max")) {
        char name[256] = {0};
        const char * q = strstr(p, "th_max = ");
        const char * w = strstr(p, "th_width = ");
        if (sscanf(p + 7, "%255s", name) == 1 && q && w) g_pipelines[name] = {atoi(q + 9), atoi(w + 11)};
    }
    if (strstr(text, "fusion stats")) g_in_fusion_stats = true;
    else if (g_in_fusion_stats) {
        const char * d = strstr(text, " - ");
        const char * c = d ? strrchr(text, ':') : nullptr;
        if (d && c && c > d) {
            std::string label(d + 3, c);
            g_fusion_stats[label] = strtoull(c + 1, nullptr, 10);
        }
    }
    if (strstr(text, "GPU name") || strstr(text, "GPU family") || strstr(text, "use concurrency") || strstr(text, "use fusion")) {
        std::string s(text);
        while (!s.empty() && (s.back() == '\n' || s.back() == ' ')) s.pop_back();
        g_device_lines.push_back(s);
    }
    if (level != GGML_LOG_LEVEL_DEBUG || g_verbose) fputs(text, stderr);
}

static std::string json_escape(const std::string & s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += c; }
        else if ((unsigned char) c < 0x20) o += ' ';
        else o += c;
    }
    return o;
}

static std::string json_strings(const std::vector<std::string> & v) {
    std::string o = "[";
    for (size_t i = 0; i < v.size(); i++) o += (i ? ",\"" : "\"") + json_escape(v[i]) + "\"";
    return o + "]";
}

static std::string pipelines_json() {
    std::string o = "[";
    bool first = true;
    for (const auto & kv : g_pipelines) {
        char b[384];
        snprintf(b, sizeof(b), "%s{\"name\":\"%s\",\"th_max\":%d,\"th_width\":%d}", first ? "" : ",", json_escape(kv.first).c_str(),
                 kv.second.first, kv.second.second);
        o += b;
        first = false;
    }
    return o + "]";
}

static bool pipeline_seen(const char * prefix) {
    for (const auto & kv : g_pipelines) if (kv.first.rfind(prefix, 0) == 0) return true;
    return false;
}

// ---------------------------------------------------------------------------------------------
// the chain graph

struct Chain {
    int n = 0;
    ggml_context * ctx = nullptr;
    ggml_cgraph * gf = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor * x0 = nullptr;
    ggml_tensor * w = nullptr;
    std::vector<ggml_tensor *> outs;   // the MUL output of each step
};

static Chain build_chain(ggml_backend_t be, int n) {
    Chain c;
    c.n = n;
    const size_t graph_size = std::max<size_t>(GGML_DEFAULT_GRAPH_SIZE, 2 * (size_t) n + 16);
    ggml_init_params ip = { ggml_tensor_overhead() * (2 * (size_t) n + 16) + ggml_graph_overhead_custom(graph_size, false), nullptr, true };
    c.ctx = ggml_init(ip);
    if (!c.ctx) die("ggml_init failed");
    c.x0 = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, D, 1);
    c.w = ggml_new_tensor_1d(c.ctx, GGML_TYPE_F32, D);
    ggml_tensor * cur = c.x0;
    for (int i = 0; i < n; i++) {
        ggml_tensor * nrm = ggml_rms_norm(c.ctx, cur, EPS);   // llama-graph.cpp build_norm: rms_norm, then mul by the weight
        cur = ggml_mul(c.ctx, nrm, c.w);
        c.outs.push_back(cur);
    }
    c.gf = ggml_new_graph_custom(c.ctx, graph_size, false);
    ggml_build_forward_expand(c.gf, cur);
    if (ggml_graph_n_nodes(c.gf) != 2 * n) die("graph node count mismatch");
    c.buf = ggml_backend_alloc_ctx_tensors(c.ctx, be);
    if (!c.buf) die("tensor allocation failed");
    return c;
}

static void free_chain(Chain & c) {
    if (c.buf) ggml_backend_buffer_free(c.buf);
    if (c.ctx) ggml_free(c.ctx);
    c = Chain();
}

static void fill_inputs(std::vector<float> & x, std::vector<float> & w) {
    x.resize(D);
    w.resize(D);
    uint32_t s = 12345u;
    for (int64_t i = 0; i < D; i++) {
        s = s * 1664525u + 1013904223u;
        x[i] = ((float) ((s >> 8) & 0xFFFF) / 65536.0f - 0.5f) * 3.4f;   // like the gemv harness's activations
        s = s * 1664525u + 1013904223u;
        w[i] = 0.5f + (float) ((s >> 8) & 0xFFFF) / 65536.0f;          // [0.5, 1.5): the chain stays normalized
    }
}

static void set_inputs(Chain & c) {
    std::vector<float> x, w;
    fill_inputs(x, w);
    ggml_backend_tensor_set(c.x0, x.data(), 0, D * sizeof(float));
    ggml_backend_tensor_set(c.w, w.data(), 0, D * sizeof(float));
}

static uint64_t g_steps_run = 0;   // norm steps encoded on Metal (for the fusion count)

// one graph: wall time from submit to completion; encode_frac = time until the async call returned / total
// (ggml-metal commits each command buffer as soon as it is encoded; near 1 means the GPU waited on the CPU)
static double run_graph(ggml_backend_t be, Chain & c, double * encode_frac) {
    const auto t0 = std::chrono::steady_clock::now();
    if (ggml_backend_graph_compute_async(be, c.gf) != GGML_STATUS_SUCCESS) die("graph compute failed");
    const auto t1 = std::chrono::steady_clock::now();
    ggml_backend_synchronize(be);
    const auto t2 = std::chrono::steady_clock::now();
    g_steps_run += (uint64_t) c.n;
    const double total = std::chrono::duration<double, std::micro>(t2 - t0).count();
    if (encode_frac) *encode_frac = std::chrono::duration<double, std::micro>(t1 - t0).count() / total;
    return total;
}

// ---------------------------------------------------------------------------------------------

struct Opts {
    std::vector<int> chains = {1, 64, 4096};
    double min_seconds = 0.3;
    int max_repeats = 8;
    double tol = 0.01;
    bool fusion = true;
    bool concurrency = true;
    bool check = false;
    bool check_only = false;
};

static double median3(double a, double b, double c) { return std::max(std::min(a, b), std::min(std::max(a, b), c)); }

struct Result { double us_per_norm, us_per_graph; int graphs; int repeats; bool settled; double encode_frac_max; std::vector<double> ms; };

static Result time_chain(ggml_backend_t be, int n, const Opts & o) {
    Chain c = build_chain(be, n);
    set_inputs(c);
    double ef = 0;
    run_graph(be, c, &ef);                                   // warm-up: pipelines, residency, first touch
    double est = 0;
    for (int i = 0; i < 3; i++) est += run_graph(be, c, &ef);
    est /= 3;
    const int graphs = std::max(1, (int) std::ceil(o.min_seconds * 1e6 / std::max(1.0, est)));

    Result r{};
    r.graphs = graphs;
    double ef_max = 0;
    // one sub-measurement = `graphs` graphs back to back (each submitted after the previous completed), per norm
    auto sub = [&]() {
        double tot = 0;
        for (int g = 0; g < graphs; g++) { tot += run_graph(be, c, &ef); ef_max = std::max(ef_max, ef); }
        return tot / ((double) graphs * n);
    };
    // one measurement = the median of 3 sub-measurements; repeated until two consecutive agree within tol
    for (int rep = 0; rep < o.max_repeats; rep++) {
        const double a = sub(), b = sub(), d = sub();
        r.ms.push_back(median3(a, b, d));
        if (r.ms.size() >= 2) {
            const double x = r.ms[r.ms.size() - 2], y = r.ms.back();
            if (std::fabs(y / x - 1) <= o.tol) { r.settled = true; break; }
        }
    }
    r.repeats = (int) r.ms.size();
    r.us_per_norm = r.ms.back();
    r.us_per_graph = r.us_per_norm * n;
    r.encode_frac_max = ef_max;
    free_chain(c);
    return r;
}

// ---------------------------------------------------------------------------------------------
// correctness: Metal against the ggml CPU backend (the same graph), and against an fp64 step computed from Metal's own
// previous step (so each step's error is local, not accumulated)

struct Diff { double max_abs = 0, max_rel = 0, max_ref = 0; int64_t nonfinite = 0; };

static void diff_into(Diff & d, const std::vector<float> & a, const std::vector<double> & r) {
    double mref = 0;
    for (double v : r) mref = std::max(mref, std::fabs(v));
    d.max_ref = std::max(d.max_ref, mref);
    const double floor_ = std::max(1e-2 * mref, 1e-30);
    for (size_t i = 0; i < r.size(); i++) {
        if (!std::isfinite(a[i]) || !std::isfinite(r[i])) { d.nonfinite++; continue; }
        const double e = std::fabs((double) a[i] - r[i]);
        d.max_abs = std::max(d.max_abs, e);
        d.max_rel = std::max(d.max_rel, e / std::max(std::fabs(r[i]), floor_));
    }
}

static std::string diff_json(const Diff & d) {
    char b[256];
    snprintf(b, sizeof(b), "{\"max_abs_diff\":%.6g,\"max_rel_diff\":%.6g,\"max_abs_ref\":%.6g,\"nonfinite\":%" PRId64 "}",
             d.max_abs, d.max_rel, d.max_ref, d.nonfinite);
    return b;
}

static bool run_check(ggml_backend_t be, ggml_backend_t cpu, const Opts & o) {
    const int n = 8;
    Chain gm = build_chain(be, n), gc = build_chain(cpu, n);
    set_inputs(gm);
    set_inputs(gc);
    if (ggml_backend_graph_compute(be, gm.gf) != GGML_STATUS_SUCCESS) die("metal check compute failed");
    g_steps_run += (uint64_t) n;
    if (ggml_backend_graph_compute(cpu, gc.gf) != GGML_STATUS_SUCCESS) die("cpu check compute failed");
    std::vector<float> x, w;
    fill_inputs(x, w);
    Diff dcpu, d64, dcpu64;
    std::vector<float> prev_m = x, prev_c = x;
    for (int i = 0; i < n; i++) {
        std::vector<float> m(D), c(D);
        ggml_backend_tensor_get(gm.outs[i], m.data(), 0, D * sizeof(float));
        ggml_backend_tensor_get(gc.outs[i], c.data(), 0, D * sizeof(float));
        diff_into(dcpu, m, std::vector<double>(c.begin(), c.end()));
        // fp64 step from each backend's own previous output
        auto ref = [&](const std::vector<float> & in) {
            double ss = 0;
            for (float v : in) ss += (double) v * v;
            const double sc = 1.0 / std::sqrt(ss / D + (double) EPS);
            std::vector<double> r(D);
            for (int64_t j = 0; j < D; j++) r[j] = (double) in[j] * sc * (double) w[j];
            return r;
        };
        diff_into(d64, m, ref(prev_m));
        diff_into(dcpu64, c, ref(prev_c));
        prev_m = m;
        prev_c = c;
    }
    free_chain(gm);
    free_chain(gc);
    const bool fused_seen = pipeline_seen("kernel_rms_norm_mul_f32");
    const bool plain_seen = pipeline_seen("kernel_rms_norm_f32");
    const bool fusion_as_expected = o.fusion ? (fused_seen && !plain_seen) : (plain_seen && !fused_seen);
    const bool ok = d64.nonfinite == 0 && dcpu.nonfinite == 0 && d64.max_rel <= 1e-5 && dcpu.max_rel <= 1e-4 && fusion_as_expected;
    printf("{\"check\":\"rms_norm+mul chain of %d, [4096,1] f32\",\"build\":\"%s\",\"fusion\":%s,\"metal_vs_fp64_step\":%s,"
           "\"metal_vs_ggml_cpu\":%s,\"ggml_cpu_vs_fp64_step\":%s,\"fused_pipeline_seen\":%s,\"plain_pipeline_seen\":%s,"
           "\"fusion_as_expected\":%s,\"pipelines\":%s,\"ok\":%s}\n",
           n, NORM_BUILD_LABEL, o.fusion ? "true" : "false", diff_json(d64).c_str(), diff_json(dcpu).c_str(), diff_json(dcpu64).c_str(),
           fused_seen ? "true" : "false", plain_seen ? "true" : "false", fusion_as_expected ? "true" : "false",
           pipelines_json().c_str(), ok ? "true" : "false");
    fflush(stdout);
    return ok;
}

// ---------------------------------------------------------------------------------------------

static void usage() {
    fprintf(stderr,
            "usage: norm_bench [--chains 1,64,4096] [--no-fusion] [--serial] [--check] [--check-only]\n"
            "                  [--min-seconds 0.3] [--max-repeats 8] [--tol 0.01] [--verbose]\n");
    exit(2);
}

int main(int argc, char ** argv) {
    Opts o;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) usage(); return argv[++i]; };
        if (a == "--chains") {
            o.chains.clear();
            std::string v = next();
            size_t p = 0;
            while (p <= v.size()) {
                size_t q = v.find(',', p);
                if (q == std::string::npos) q = v.size();
                if (q > p) o.chains.push_back(atoi(v.substr(p, q - p).c_str()));
                p = q + 1;
            }
        }
        else if (a == "--no-fusion") o.fusion = false;
        else if (a == "--serial") o.concurrency = false;
        else if (a == "--check") o.check = true;
        else if (a == "--check-only") { o.check = true; o.check_only = true; }
        else if (a == "--min-seconds") o.min_seconds = atof(next().c_str());
        else if (a == "--max-repeats") o.max_repeats = std::max(2, atoi(next().c_str()));
        else if (a == "--tol") o.tol = atof(next().c_str());
        else if (a == "--verbose") g_verbose = true;
        else usage();
    }
    for (int n : o.chains) if (n < 1) usage();

    // read when the Metal device is created (ggml-metal-device.m:1310-1313) and the context (ggml-metal-context.m:142):
    // set before any backend call. FUSION_DEBUG=1 only counts fusions (printed at free); it adds no per-op logging.
    if (o.fusion) unsetenv("GGML_METAL_FUSION_DISABLE"); else setenv("GGML_METAL_FUSION_DISABLE", "1", 1);
    if (o.concurrency) unsetenv("GGML_METAL_CONCURRENCY_DISABLE"); else setenv("GGML_METAL_CONCURRENCY_DISABLE", "1", 1);
    if (!getenv("GGML_METAL_FUSION_DEBUG")) setenv("GGML_METAL_FUSION_DEBUG", "1", 1);

    ggml_log_set(log_cb, nullptr);
    ggml_backend_t be = ggml_backend_metal_init();
    if (!be) die("ggml_backend_metal_init failed");
    fprintf(stderr, "[%s] backend %s, device %s, fusion %s, concurrency %s\n", NORM_BUILD_LABEL, ggml_backend_name(be),
            ggml_backend_dev_description(ggml_backend_get_device(be)), o.fusion ? "on" : "off", o.concurrency ? "on" : "off");
    {
        std::string ch = "[";
        for (size_t i = 0; i < o.chains.size(); i++) ch += (i ? "," : "") + std::to_string(o.chains[i]);
        ch += "]";
        printf("{\"build\":\"%s\",\"header\":true,\"device\":%s,\"fusion\":%s,\"concurrency\":%s,\"chains\":%s,\"d\":%" PRId64 ","
               "\"eps\":%g,\"min_seconds\":%g,\"max_repeats\":%d,\"tol\":%g}\n",
               NORM_BUILD_LABEL, json_strings(g_device_lines).c_str(), o.fusion ? "true" : "false", o.concurrency ? "true" : "false",
               ch.c_str(), D, (double) EPS, o.min_seconds, o.max_repeats, o.tol);
        fflush(stdout);
    }

    int status = 0;
    if (o.check) {
        ggml_backend_t cpu = ggml_backend_cpu_init();
        if (!cpu) die("ggml_backend_cpu_init failed");
        ggml_backend_cpu_set_n_threads(cpu, 4);
        if (!run_check(be, cpu, o)) status = 1;
        ggml_backend_free(cpu);
    }

    if (!o.check_only) {
        std::map<int, Result> res;
        for (int n : o.chains) {
            fprintf(stderr, "[%s] chain %d (fusion %s)\n", NORM_BUILD_LABEL, n, o.fusion ? "on" : "off");
            const Result r = time_chain(be, n, o);
            res[n] = r;
            std::string ms = "[";
            for (size_t i = 0; i < r.ms.size(); i++) { char b[32]; snprintf(b, sizeof(b), "%s%.4f", i ? "," : "", r.ms[i]); ms += b; }
            ms += "]";
            // the dispatch the host code makes (ggml-metal-ops.cpp:4873-4893): one threadgroup per row (ne01 = 1),
            // nth threads: 32, doubled while < ne00/4 = 1024 and < the pipeline's th_max, at most 1024
            const char * kname = o.fusion ? "kernel_rms_norm_mul_f32_4" : "kernel_rms_norm_f32_4";
            int th_max = -1;
            auto it = g_pipelines.find(kname);
            if (it != g_pipelines.end()) th_max = it->second.first;
            int nth = 32;
            if (th_max > 0) { while (nth < 1024 && nth < th_max) nth *= 2; nth = std::min(nth, th_max); nth = std::min(nth, 1024); }
            printf("{\"build\":\"%s\",\"subject\":\"rms_norm+mul\",\"fusion\":%s,\"concurrency\":%s,\"chain\":%d,\"nodes\":%d,"
                   "\"us_per_norm\":%.4f,\"us_per_graph\":%.3f,\"graphs_per_sub\":%d,\"repeats\":%d,\"settled\":%s,"
                   "\"measurements_us\":%s,\"encode_frac_max\":%.3f,\"encode_bound\":%s,"
                   "\"launch\":{\"kernel\":\"%s\",\"threadgroups\":[1,1,1],\"threads_per_threadgroup\":%d,\"th_max\":%d}}\n",
                   NORM_BUILD_LABEL, o.fusion ? "true" : "false", o.concurrency ? "true" : "false", n, 2 * n, r.us_per_norm,
                   r.us_per_graph, r.graphs, r.repeats, r.settled ? "true" : "false", ms.c_str(), r.encode_frac_max,
                   r.encode_frac_max > 0.9 ? "true" : "false", kname, nth, th_max);
            fflush(stdout);
        }
        // marginal cost per norm between the two longest chains (removes the per-graph submit and wait)
        if (o.chains.size() >= 2) {
            std::vector<int> c = o.chains;
            std::sort(c.begin(), c.end());
            const int n1 = c[c.size() - 2], n2 = c.back();
            if (n2 > n1) {
                const double m = (res[n2].us_per_graph - res[n1].us_per_graph) / (double) (n2 - n1);
                printf("{\"build\":\"%s\",\"subject\":\"rms_norm+mul\",\"fusion\":%s,\"concurrency\":%s,\"marginal\":true,\"from\":%d,\"to\":%d,"
                       "\"us_per_norm\":%.4f}\n",
                       NORM_BUILD_LABEL, o.fusion ? "true" : "false", o.concurrency ? "true" : "false", n1, n2, m);
                fflush(stdout);
            }
        }
    }

    const uint64_t steps = g_steps_run;
    ggml_backend_free(be);   // prints the fusion stats (captured by log_cb)
    std::string fs = "{";
    bool first = true;
    for (const auto & kv : g_fusion_stats) {
        char b[256];
        snprintf(b, sizeof(b), "%s\"%s\":%" PRIu64, first ? "" : ",", json_escape(kv.first).c_str(), kv.second);
        fs += b;
        first = false;
    }
    fs += "}";
    const uint64_t fused = g_fusion_stats.count("RMS_NORM+MUL") ? g_fusion_stats["RMS_NORM+MUL"] : 0;
    printf("{\"build\":\"%s\",\"fusion_stats\":%s,\"fusion\":%s,\"metal_norm_steps\":%" PRIu64 ",\"rms_norm_mul_fused\":%" PRIu64 ","
           "\"all_fused\":%s,\"pipelines\":%s}\n",
           NORM_BUILD_LABEL, fs.c_str(), o.fusion ? "true" : "false", steps, fused, (o.fusion ? fused >= steps : fused == 0) ? "true" : "false",
           pipelines_json().c_str());
    fflush(stdout);
    return status;
}
