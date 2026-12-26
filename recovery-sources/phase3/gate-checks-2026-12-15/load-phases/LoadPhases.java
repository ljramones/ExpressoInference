import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Locale;
import org.dynamisengine.nn.inference.llama31metal.LlamaModel;

/**
 * Phase 3 gate, the load follow-up (the maintainer, 2026-12-15 14:00, decision 1): one fresh process opens the model once,
 * as QualRun and PromptAB do (LlamaModel.open(gguf, capacity, FP16_RECONSTRUCTION)), and writes the wall time of the open
 * and the engine's own load counters. A JFR method-timing recording, started on the command line, times the phases (device
 * open, pipeline creation, buffer allocation, repack, upload and the Phase 3 additions) without any change to the engine.
 * Untimed: not in a timing window; the numbers attribute the time, they are not a qualification figure.
 * Usage: java -cp ARM_JAR:RUNTIME:CLASSES LoadPhases GGUF CAPACITY OUT.json
 */
public final class LoadPhases {
    public static void main(String[] args) throws Exception {
        Path gguf = Path.of(args[0]), out = Path.of(args[2]);
        int capacity = Integer.parseInt(args[1]);
        long t0 = System.nanoTime();
        String json;
        try (var model = LlamaModel.open(gguf, capacity, LlamaModel.PrefillPrecision.FP16_RECONSTRUCTION)) {
            double openMs = (System.nanoTime() - t0) / 1e6;
            var l = model.loadTimes();
            json = String.format(Locale.ROOT,
                    "{\"capacity\": %d, \"open_ms\": %.3f, \"load_total_ms\": %.3f, \"load_open_validate_ms\": %.3f, "
                    + "\"load_repack_ms\": %.3f, \"load_upload_ms\": %.3f, \"load_range_ms\": %.3f, \"eager_pipelines\": \"%s\"}",
                    capacity, openMs, l.totalReadyNs() / 1e6, l.ggufOpenAndValidationNs() / 1e6, l.matrixRepackNs() / 1e6,
                    l.uploadAndWaitNs() / 1e6, l.reconstructionRangeNs() / 1e6, System.getProperty("expresso.eagerPipelines", "(default)"));
        }
        Files.writeString(out, json + "\n");
        System.out.println("LOADPHASES_COMPLETE " + json);
    }
}
