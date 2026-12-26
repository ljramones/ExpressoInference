#!/usr/bin/env python3
"""Make a cold-weight variant of llama.cpp b12977's test-backend-ops (perf mode) in a copy.

Stock perf mode adds the SAME node n_runs times, so every call re-reads one weight tensor: a
4096x4096 Q4_K matrix (9.4 MB) or 14336x4096 (33 MB) stays in the M4 Max system-level cache and the
GEMV is timed hot. With TBO_ROTATE_BYTES=B set, this variant builds ceil(B / src0 bytes) copies of
the op (each its own weights and inputs) and cycles through them, so with B >= 4x the SLC no call
finds its weights cached, as in a decode step (Magnitude's tuner times its kernels the same way).
Unset, behaviour is stock. Independent copies have no hazards, so run it with
GGML_METAL_CONCURRENCY_DISABLE=1 to keep one GEMV in flight at a time (as in a dependent chain).

  python3 -I make_tbo_rotate.py SRC_TEST_BACKEND_OPS_CPP OUT_DIR

writes OUT_DIR/test-backend-ops-rotate.cpp and OUT_DIR/test-backend-ops-rotate.patch. The oracle
source tree is only read.
"""
import difflib
import sys
from pathlib import Path

src = Path(sys.argv[1])
out = Path(sys.argv[2])
text = src.read_text()
start = text.index("    bool eval_perf(ggml_backend_t backend, const char * op_names_filter, printer * output_printer) {")
end = text.index("    bool eval_support(", start)
body = text[start:end]


def sub(old, new):
    global body
    assert body.count(old) == 1, f"anchor not unique in eval_perf: {old!r}"
    body = body.replace(old, new)


sub("/* .mem_size = */ ggml_tensor_overhead()*128 + ggml_graph_overhead_custom(graph_nodes, false),",
    "/* .mem_size = */ ggml_tensor_overhead()*128*TBO_MAX_COPIES + ggml_graph_overhead_custom(graph_nodes, false),")
sub("        ggml_backend_buffer_ptr buf_weights(nullptr);\n",
    """        // tbo-rotate: independent copies of the op, cycled so no call finds its weights cached
        std::vector<ggml_tensor *> outs = { out };
        {
            const char * env = getenv("TBO_ROTATE_BYTES");
            const size_t want = env ? (size_t) strtoull(env, nullptr, 10) : 0;
            const size_t w = out->src[0] ? ggml_nbytes(out->src[0]) : 0;
            if (want > 0 && w > 0) {
                const size_t copies = std::min<size_t>(TBO_MAX_COPIES, (want + w - 1) / w);
                for (size_t i = 1; i < copies; i++) {
                    outs.push_back(build_graph(ctx.get(), ctx_weights.get()));
                }
                fprintf(stderr, "tbo-rotate: %s %s: %zu copies of a %zu-byte src0\\n", current_op_name.c_str(), vars().c_str(), outs.size(), w);
            }
        }

        ggml_backend_buffer_ptr buf_weights(nullptr);
""")
sub("""        for (int i = 1; i < n_runs; i++) {
            ggml_graph_add_node(gf, out);
        }
""", """        for (int i = 1; i < n_runs; i++) {
            ggml_tensor * o = outs[i % outs.size()];
            if ((size_t) i < outs.size()) {
                ggml_build_forward_expand(gf, o);
            } else {
                ggml_graph_add_node(gf, o);
            }
        }
""")
sub("if (ggml_is_view_op(ggml_graph_node(gf, i)->op) || ggml_graph_node(gf, i) == out) {",
    "if (ggml_is_view_op(ggml_graph_node(gf, i)->op) || std::find(outs.begin(), outs.end(), ggml_graph_node(gf, i)) != outs.end()) {")

patched = text[:start] + body + text[end:]
anchor = '#include "ggml-cpp.h"\n'
assert patched.count(anchor) == 1
patched = patched.replace(anchor, anchor + "\n#define TBO_MAX_COPIES 512\n")
out.mkdir(parents=True, exist_ok=True)
(out / "test-backend-ops-rotate.cpp").write_text(patched)
diff = difflib.unified_diff(text.splitlines(True), patched.splitlines(True),
                            "a/tests/test-backend-ops.cpp", "b/tests/test-backend-ops.cpp")
(out / "test-backend-ops-rotate.patch").write_text("".join(diff))
print(out / "test-backend-ops-rotate.cpp")
