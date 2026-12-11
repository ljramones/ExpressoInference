package org.dynamisengine.nn.inference.llama31metal;

import java.io.BufferedOutputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;

/**
 * Phase 2a instrument (W0): captures real decode operands of the qualified Llama 3.1 8B checkpoint for the per-operation
 * order check. It runs teacher-forced decode steps after a prefix of each requested depth, and records the FP16 input
 * row of every single-row projection of the chosen layers and of the vocabulary head. It writes those rows, with each
 * weight in the kernel's packed layout, as a GOQ1 operand set (read by DynamisMLKernels' QuantizedOrderCheckProbe).
 * <p>
 * GOQ1, little-endian: {@code "GOQ1"}, int groups; per group: UTF-8 tensor name and format name (int length then
 * bytes), int block, int rows (n), int cols (k), long packed length, the packed bytes, int row count, then the rows
 * (k FP16 values each).
 * <p>
 * Usage: {@code CaptureProjectionOperands GGUF TOKENS.csv OUT.goq DEPTHS STEPS LAYERS}, for example
 * {@code model.gguf bench/fixtures/tokens-32k.csv pv.goq 4096,32768 8 0,15,31}. Hold the GPU lock while it runs.
 */
public final class CaptureProjectionOperands {
    static final List<String> PROJECTIONS = List.of("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down");

    public static void main(String[] args) throws Exception {
        Path gguf = Path.of(args[0]), tokens = Path.of(args[1]), out = Path.of(args[2]);
        int[] depths = ints(args[3]);
        int steps = Integer.parseInt(args[4]);
        Set<String> wanted = new TreeSet<>(Set.of("output.weight"));
        for (int layer : ints(args[5])) for (String p : PROJECTIONS) wanted.add("blk." + layer + "." + p + ".weight");
        int maxDepth = 0;
        for (int d : depths) maxDepth = Math.max(maxDepth, d);
        int[] ids = tokens(tokens, maxDepth + steps);
        Map<String, List<byte[]>> rows = new LinkedHashMap<>();
        for (int depth : depths) {
            try (var model = LlamaModel.open(gguf, depth + steps, LlamaModel.PrefillPrecision.FP16_RECONSTRUCTION);
                 var session = model.session()) {
                session.prefill(java.util.Arrays.copyOf(ids, depth));
                model.captureProjections(new MetalGraph.ProjectionCapture() {
                    @Override public boolean wants(String weight) { return wanted.contains(weight); }
                    @Override public void accept(String weight, byte[] row) { rows.computeIfAbsent(weight, w -> new ArrayList<>()).add(row); }
                });
                for (int s = 0; s < steps; s++) session.decode(ids[depth + s]);
                model.captureProjections(null);
            }
            System.out.println("depth " + depth + ": captured " + rows.values().stream().mapToInt(List::size).sum() + " rows so far");
        }
        try (var file = Gguf.open(gguf); OutputStream stream = Files.newOutputStream(out);
             var data = new DataOutputStream(new BufferedOutputStream(stream, 1 << 20))) {
            data.write("GOQ1".getBytes(StandardCharsets.US_ASCII));
            writeInt(data, rows.size());
            for (var entry : rows.entrySet()) {
                var packed = file.matrix(entry.getKey());
                var m = packed.matrix();
                writeString(data, entry.getKey());
                writeString(data, m.format().name());
                writeInt(data, m.block()); writeInt(data, m.rows()); writeInt(data, m.cols());
                writeLong(data, packed.bytes().length);
                data.write(packed.bytes());
                writeInt(data, entry.getValue().size());
                for (byte[] row : entry.getValue()) {
                    if (row.length != 2 * m.cols()) throw new IllegalStateException(entry.getKey() + " row of " + row.length + " bytes");
                    data.write(row);
                }
                System.out.println(entry.getKey() + " " + m.format() + " " + m.rows() + "x" + m.cols() + ": " + entry.getValue().size() + " rows");
            }
        }
    }

    static int[] ints(String csv) {
        return java.util.Arrays.stream(csv.split(",")).mapToInt(Integer::parseInt).toArray();
    }

    static int[] tokens(Path csv, int needed) throws IOException {
        var lines = Files.readAllLines(csv);
        if (!lines.getFirst().equals("position,input_token") || lines.size() - 1 < needed)
            throw new IllegalArgumentException("token inventory needs " + needed + " rows");
        int[] ids = new int[needed];
        for (int i = 0; i < needed; i++) ids[i] = Integer.parseInt(lines.get(i + 1).split(",")[1]);
        return ids;
    }

    static void writeInt(DataOutputStream d, int v) throws IOException { d.writeInt(Integer.reverseBytes(v)); }
    static void writeLong(DataOutputStream d, long v) throws IOException { d.writeLong(Long.reverseBytes(v)); }
    static void writeString(DataOutputStream d, String s) throws IOException {
        byte[] b = s.getBytes(StandardCharsets.UTF_8);
        writeInt(d, b.length);
        d.write(b);
    }
}
