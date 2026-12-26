import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.HexFormat;
import org.dynamisengine.nn.inference.llama31metal.LlamaModel;

/**
 * Warmed 512-token prefill through the public session API, identical for the pre-split and post-split packages.
 * Args: GGUF tokens.csv packed|direct warmups repetitions output-dir. Each repetition truncates to 0 and prefills the
 * first 512 ledger tokens; the timed boundary is the prefill call, which returns the final row's full FP32 logits.
 */
public final class Prefill512 {
    public static void main(String[] args) throws Exception {
        var lines = Files.readAllLines(Path.of(args[1]));
        if (!lines.getFirst().equals("position,input_token")) throw new IllegalArgumentException("token ledger");
        int[] ids = new int[512];
        for (int i = 0; i < 512; i++) {
            var f = lines.get(i + 1).split(",");
            if (Integer.parseInt(f[0]) != i) throw new IllegalArgumentException("position");
            ids[i] = Integer.parseInt(f[1]);
        }
        var precision = switch (args[2]) {
            case "packed" -> LlamaModel.PrefillPrecision.PACKED;
            case "direct" -> LlamaModel.PrefillPrecision.ALLOW_FP16_AT_512;
            default -> throw new IllegalArgumentException("precision");
        };
        int warmups = Integer.parseInt(args[3]), reps = Integer.parseInt(args[4]);
        Path out = Files.createDirectories(Path.of(args[5]));
        try (var model = LlamaModel.open(Path.of(args[0]), 1024, precision); var session = model.session();
             var csv = Files.newBufferedWriter(out.resolve("prefill512.csv"))) {
            csv.write("phase,rep,tokens,wall_ns,logits_sha256\n");
            String first = null;
            for (int r = 0; r < warmups + reps; r++) {
                session.truncate(0);
                long t = System.nanoTime();
                float[] logits = session.prefill(ids);
                long ns = System.nanoTime() - t;
                String hash = sha256(logits);
                if (first == null) first = hash;
                if (!first.equals(hash)) throw new IllegalStateException("prefill logits changed between repetitions");
                csv.write((r < warmups ? "warmup" : "timed") + "," + r + ",512," + ns + "," + hash + "\n");
            }
            Files.writeString(out.resolve("summary.txt"), "precision=" + args[2] + "\nreconstruction_weights="
                    + model.reconstructionWeightCount() + "\nlogits_sha256=" + first + "\nready_ns=" + model.loadTimes().totalReadyNs() + "\n");
        }
    }

    private static String sha256(float[] values) throws Exception {
        var bytes = ByteBuffer.allocate(4 * values.length).order(ByteOrder.LITTLE_ENDIAN);
        bytes.asFloatBuffer().put(values);
        return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(bytes.array()));
    }
}
