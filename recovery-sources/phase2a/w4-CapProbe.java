import org.dynamisengine.nn.inference.llama31metal.LlamaModel;
import java.nio.file.*;
import java.util.*;

/** How often top-p over the 1,024 most likely tokens differs from top-p over the whole vocabulary: top-1,024 mass < p. */
public class CapProbe {
    static final double[] TS = {0.6, 0.8, 1.0, 1.2, 1.5, 2.0};
    static final double[] PS = {0.9, 0.95, 0.99};
    public static void main(String[] a) throws Exception {
        Path gguf = Path.of(a[0]); int depth = Integer.parseInt(a[1]); int steps = Integer.parseInt(a[2]);
        List<String> lines = Files.readAllLines(Path.of(a[3]));
        int[] prompt = new int[depth];
        for (int i = 0; i < depth; i++) prompt[i] = Integer.parseInt(lines.get(i + 1).split(",")[1].trim());
        long[][] binds = new long[TS.length][PS.length];
        double[][] minMass = new double[TS.length][PS.length];
        for (double[] r : minMass) Arrays.fill(r, 1.0);
        var rng = new SplittableRandom(20261211);
        try (var model = LlamaModel.open(gguf, depth + steps + 16); var s = model.session()) {
            float[] logits = s.prefill(prompt);
            for (int step = 0; step < steps; step++) {
                float[] sorted = logits.clone();
                Arrays.sort(sorted);   // ascending
                int n = sorted.length; double mx = sorted[n - 1];
                for (int ti = 0; ti < TS.length; ti++) {
                    double total = 0, top = 0;
                    for (int j = 0; j < n; j++) { double e = Math.exp((sorted[j] - mx) / TS[ti]); total += e; if (j >= n - 1024) top += e; }
                    double mass = top / total;
                    for (int pi = 0; pi < PS.length; pi++) {
                        if (mass < PS[pi]) binds[ti][pi]++;
                        minMass[ti][pi] = Math.min(minMass[ti][pi], mass);
                    }
                }
                // the trajectory: sample at temperature TT with top-p PP over the whole vocabulary (args 4 and 5)
                double TT = Double.parseDouble(a[4]), PP = Double.parseDouble(a[5]);
                Integer[] order = new Integer[logits.length];
                for (int j = 0; j < order.length; j++) order[j] = j;
                final float[] lg = logits;
                Arrays.sort(order, (x, y) -> Float.compare(lg[y], lg[x]));
                double total = 0; for (float l : logits) total += Math.exp((l - mx) / TT);
                double keep = 0; int cut = 0;
                while (cut < order.length) { keep += Math.exp((logits[order[cut]] - mx) / TT); cut++; if (keep >= PP * total) break; }
                double u = rng.nextDouble() * keep, run = 0; int tok = order[0];
                for (int j = 0; j < cut; j++) { run += Math.exp((logits[order[j]] - mx) / TT); if (run >= u) { tok = order[j]; break; } }
                if (tok == 128001 || tok == 128009) tok = 13;   // keep going past end-of-text: a period
                logits = s.decode(tok);
            }
        }
        System.out.printf("CAP-PROBE depth=%d steps=%d (trajectory sampled at T=%s top-p %s, seed 20261211)%n", depth, steps, a[4], a[5]);
        for (int ti = 0; ti < TS.length; ti++) for (int pi = 0; pi < PS.length; pi++)
            System.out.printf("CAP-PROBE T=%.1f p=%.2f binds %d of %d steps (%.2f%%), smallest top-1024 mass %.4f%n",
                    TS[ti], PS[pi], binds[ti][pi], steps, 100.0 * binds[ti][pi] / steps, minMass[ti][pi]);
    }
}
