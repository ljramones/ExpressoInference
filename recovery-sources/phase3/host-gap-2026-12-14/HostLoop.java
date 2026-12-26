import java.nio.file.Path;
import java.time.Duration;
import java.util.SplittableRandom;
import jdk.jfr.Configuration;
import jdk.jfr.Recording;
import org.dynamisengine.nn.inference.llama31metal.LlamaModel;

/**
 * Host-gap investigation (Larry, 2026-12-14 23:35, addition to rule 2c). UNTIMED: one process, one depth. An unprofiled
 * prefill of DEPTH tokens, then a JFR recording (the "profile" settings, Java execution samples and native method samples
 * every 1 ms) around CYCLES pipelined generate() cycles of 128 greedy tokens from the last prompt token, the request path's
 * decode loop. No dispatch profiling. The recording is written to OUT.jfr; the step count and the engine's own per-step
 * host gaps (inter-token wall - GPU) for the recorded cycles are printed, for the report only (JFR perturbs them).
 * Usage: java -cp ARM_JAR:RUNTIME:CLASSES HostLoop GGUF DEPTH CYCLES OUT.jfr
 */
public final class HostLoop {
    public static void main(String[] args) throws Exception {
        Path gguf = Path.of(args[0]);
        int depth = Integer.parseInt(args[1]), cycles = Integer.parseInt(args[2]), ngen = 128;
        Path out = Path.of(args[3]);
        var rnd = new SplittableRandom(4242);
        int[] prompt = new int[depth];
        prompt[0] = 128000;
        for (int i = 1; i < depth; i++) prompt[i] = 1000 + rnd.nextInt(20000);
        try (var model = LlamaModel.open(gguf, depth + ngen + 2, LlamaModel.PrefillPrecision.FP16_RECONSTRUCTION);
             var session = model.session()) {
            session.generate(prompt, 1, 0.0, 7L);                               // unprofiled prefill
            session.truncate(depth - 1);
            session.generate(new int[] {prompt[depth - 1]}, ngen, 0.0, 7L);     // one cycle unrecorded (warm)
            try (var rec = new Recording(Configuration.getConfiguration("profile"))) {
                rec.enable("jdk.ExecutionSample").withPeriod(Duration.ofMillis(1));
                rec.enable("jdk.NativeMethodSample").withPeriod(Duration.ofMillis(1));
                rec.start();
                long steps = 0, t0 = System.nanoTime();
                double gapSum = 0;
                for (int c = 0; c < cycles; c++) {
                    session.truncate(depth - 1);
                    int[] tokens = session.generate(new int[] {prompt[depth - 1]}, ngen, 0.0, 7L + c);
                    steps += tokens.length;
                    var t = session.lastGeneration();
                    long[] gaps = t.interTokenNs(), gpu = t.stepGpuNs();
                    for (int i = 1; i < gpu.length && i - 1 < gaps.length; i++) gapSum += (gaps[i - 1] - gpu[i]) / 1e6;
                }
                long wall = System.nanoTime() - t0;
                rec.stop();
                rec.dump(out);
                System.out.printf("host loop: depth %d, %d cycles, %d steps, %.1f s, %.3f ms wall per step; mean (inter-token wall - GPU) %.3f ms "
                        + "(JFR on: report only); recording %s%n", depth, cycles, steps, wall / 1e9, wall / 1e6 / steps,
                        gapSum / Math.max(1, steps - cycles), out);
            }
        }
    }
}
