#!/usr/bin/env python3
"""Exact Metal dispatch / barrier / encoder counts per graph for llama.cpp b12977 (NOT RUN YET: needs a build).

GGML_METAL_GRAPH_DEBUG=1 logs one line per encoded node: it shows node-level barriers (a node not
marked `(concurrent)` follows a memoryBarrierWithScope:Buffers) and encoders (`node[    0]` starts a
256-node chunk = one command buffer + one compute encoder), but not the extra dispatches and barriers
some ops issue inside their encode (FLASH_ATTN_EXT pad / main / reduce, fused RMS_NORM, BIN). This
patch counts them at the Metal call itself: every dispatchThreadgroups, every memoryBarrierWithScope
and every compute encoder, printed per graph compute when GGML_METAL_COUNT is set:

  ggml-metal-count: nodes=N dispatches=D barriers=B encoders=E

Usage (after "W3 done"):
  python3 -I make_llama_metal_counters.py ~/.cache/expresso-oracle/llama.cpp-1579b0254527/src \
      ~/.cache/expresso-bench/llama.cpp-1579b0254527-counters
then build (prints the commands). The oracle tree is only read; the copy excludes the top-level build*/, models/ and .git.
"""
import shutil
import sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
tree = dst / "src"
if tree.exists():
    sys.exit(f"{tree} exists; remove it first")
def _root_only(directory, names):
    # skip only the top-level build trees, vocab models and .git: src/models, tools/mtmd/models and
    # common/build-info.cpp.in are sources the build needs
    if Path(directory) != src:
        return []
    return [n for n in names if n in ("models", ".git") or n == "build" or n.startswith("build-") and (src / n).is_dir()]


shutil.copytree(src, tree, ignore=_root_only)


def patch(path, old, new):
    text = path.read_text()
    assert text.count(old) == 1, f"{path.name}: anchor not unique: {old[:60]!r}"
    path.write_text(text.replace(old, new))


metal = tree / "ggml/src/ggml-metal"
dev = metal / "ggml-metal-device.m"
patch(dev, "ggml_metal_encoder_t ggml_metal_encoder_init(ggml_metal_cmd_buf_t cmd_buf_raw, bool concurrent) {\n",
      "#include <stdatomic.h>\n"
      "static _Atomic long ggml_metal_count_dispatch = 0;\n"
      "static _Atomic long ggml_metal_count_barrier  = 0;\n"
      "static _Atomic long ggml_metal_count_encoder  = 0;\n"
      "void ggml_metal_counts_take(long * d, long * b, long * e);\n"
      "void ggml_metal_counts_take(long * d, long * b, long * e) {\n"
      "    *d = atomic_exchange(&ggml_metal_count_dispatch, 0);\n"
      "    *b = atomic_exchange(&ggml_metal_count_barrier, 0);\n"
      "    *e = atomic_exchange(&ggml_metal_count_encoder, 0);\n"
      "}\n\n"
      "ggml_metal_encoder_t ggml_metal_encoder_init(ggml_metal_cmd_buf_t cmd_buf_raw, bool concurrent) {\n"
      "    atomic_fetch_add(&ggml_metal_count_encoder, 1);\n")
patch(dev, "    [encoder->obj dispatchThreadgroups:MTLSizeMake(tg0, tg1, tg2) threadsPerThreadgroup:MTLSizeMake(tptg0, tptg1, tptg2)];\n",
      "    atomic_fetch_add(&ggml_metal_count_dispatch, 1);\n"
      "    [encoder->obj dispatchThreadgroups:MTLSizeMake(tg0, tg1, tg2) threadsPerThreadgroup:MTLSizeMake(tptg0, tptg1, tptg2)];\n")
patch(dev, "    [encoder->obj memoryBarrierWithScope:MTLBarrierScopeBuffers];\n",
      "    atomic_fetch_add(&ggml_metal_count_barrier, 1);\n"
      "    [encoder->obj memoryBarrierWithScope:MTLBarrierScopeBuffers];\n")
ctx = metal / "ggml-metal-context.m"
patch(ctx, "enum ggml_status ggml_metal_graph_compute(ggml_metal_t ctx, struct ggml_cgraph * gf) {\n",
      "void ggml_metal_counts_take(long * d, long * b, long * e);\n"
      "static void ggml_metal_counts_print(const struct ggml_cgraph * gf) {\n"
      "    if (getenv(\"GGML_METAL_COUNT\") == NULL) { return; }\n"
      "    long d, b, e; ggml_metal_counts_take(&d, &b, &e);\n"
      "    fprintf(stderr, \"ggml-metal-count: nodes=%d dispatches=%ld barriers=%ld encoders=%ld\\n\", gf->n_nodes, d, b, e);\n"
      "}\n\n"
      "enum ggml_status ggml_metal_graph_compute(ggml_metal_t ctx, struct ggml_cgraph * gf) {\n")
patch(ctx, "                i0 = i1;\n            }\n\n            return GGML_STATUS_SUCCESS;\n",
      "                i0 = i1;\n            }\n\n            ggml_metal_counts_print(gf);\n            return GGML_STATUS_SUCCESS;\n")
build = dst / "build"
print(f"patched copy: {tree}")
print("build (after W3 done):")
print(f"  cmake -S {tree} -B {build} -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_METAL=ON "
      "-DGGML_METAL_EMBED_LIBRARY=ON -DGGML_NATIVE=ON -DGGML_BACKEND_DL=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF "
      "-DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF")
print(f"  cmake --build {build} --target llama-bench")
print(f"run: GGML_METAL_COUNT=1 {build}/bin/llama-bench -m MODEL -p 0 -n 4 -d 0 -r 1 --no-warmup -fa on -o json -v")
