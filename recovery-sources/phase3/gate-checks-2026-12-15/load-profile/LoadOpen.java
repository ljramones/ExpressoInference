import java.nio.file.Path;
import org.dynamisengine.nn.inference.llama31metal.LlamaModel;

/**
 * Phase 3 gate, the load item (untimed attribution, 2026-12-15). Opens the model exactly as QualRun does
 * (LlamaModel.open(gguf, depth + ngen, FP16_RECONSTRUCTION)), REPEAT times in one process, printing each open's wall time,
 * so that a JFR recording (started on the command line) can attribute the time of a load. Nothing is generated.
 * Usage: java -cp ARM_JAR:RUNTIME:CLASSES LoadOpen GGUF CAPACITY REPEAT
 */
public final class LoadOpen {
    public static void main(String[] args) throws Exception {
        Path gguf = Path.of(args[0]);
        int capacity = Integer.parseInt(args[1]), repeat = Integer.parseInt(args[2]);
        for (int i = 0; i < repeat; i++) {
            long t0 = System.nanoTime();
            try (var model = LlamaModel.open(gguf, capacity, LlamaModel.PrefillPrecision.FP16_RECONSTRUCTION)) {
                System.out.printf("open %d: %.1f ms (mode %s)%n", i, (System.nanoTime() - t0) / 1e6, model.numericMode());
            }
        }
    }
}
