import java.io.*;
import java.nio.*;
import java.nio.file.*;
import java.time.Duration;
import java.util.*;
import org.dynamisengine.gpu.api.compute.*;
import org.dynamisengine.nn.gpu.primitives.*;

/**
 * Runs every product of a GEMM operand set (GOS1) through GemmF16 with each requested algorithm on the Metal device,
 * and writes C for each to OUT/<algorithm>.f32, in file order. "AUTO" is the library's own selection (shape dispatch);
 * the algorithm it picks for each group's first shape is printed. FP32 inputs and FP32 output.
 *
 * GOS1 (little-endian): "GOS1", int groups; per group: int kmax, int n, int transposeB, float[kmax*n] B
 * (row-major [kmax][n], or [n][kmax] when transposed), int products; per product: int m, int k, float[m*k] A
 * (row-major). A product multiplies A by B's first k rows (or columns).
 * Usage: OrderCheck OPERANDS.gos OUT-DIR ALGORITHM[,ALGORITHM...]   (TILED, SIMDGROUP_MATRIX, SKINNY, SMALL, AUTO)
 */
public final class OrderCheck {
    record Product(int m, int k, float[] a) {}
    record Group(int kmax, int n, boolean transposeB, float[] b, List<Product> products) {}

    public static void main(String[] args) throws Exception {
        var groups = read(Path.of(args[0]));
        Path out = Files.createDirectories(Path.of(args[1]));
        var adapter = GpuProvider.installed().stream().filter(p -> p.backend() == Backend.METAL)
                .flatMap(p -> p.adapters().stream()).filter(a -> a.name().equals("Apple M4 Max")).findFirst().orElseThrow();
        try (var device = adapter.open()) {
            for (String name : args[2].split(",")) {
                boolean auto = name.equals("AUTO");
                var algorithm = auto ? null : GemmF16.Algorithm.valueOf(name);
                if (!auto && !GemmF16.supports(device, algorithm, GemmF16.Input.FP32)) { System.out.println(name + ": not supported for FP32 input"); continue; }
                try (var gemm = auto ? GemmF16.create(device, GemmF16.Input.FP32, Precision.FP32)
                                     : GemmF16.create(device, algorithm, GemmF16.Input.FP32, Precision.FP32);
                     var file = new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(out.resolve(name + ".f32"))))) {
                    var picked = new TreeMap<String, Integer>();
                    for (var g : groups) run(device, gemm, g, file, picked);
                    System.out.println(name + ": done" + (auto ? "; selected " + picked : ""));
                }
            }
        }
    }

    static void run(GpuDevice device, GemmF16 gemm, Group g, DataOutputStream file, Map<String, Integer> picked) throws IOException {
        var buffers = new ArrayList<GpuBuffer>();
        try {
            var b = buffer(device, 4L * g.b().length, buffers);
            var as = new GpuBuffer[g.products().size()];
            var cs = new GpuBuffer[as.length];
            var reads = new GpuReadback[as.length];
            try (var e = device.encoder()) {
                e.upload(b, bytes(g.b()));
                for (int i = 0; i < as.length; i++) {
                    var p = g.products().get(i);
                    as[i] = buffer(device, 4L * p.a().length, buffers);
                    cs[i] = buffer(device, 4L * p.m() * g.n(), buffers);
                    e.upload(as[i], bytes(p.a()));
                    var shape = new GemmF16.Shape(p.m(), g.n(), p.k(), p.k(), g.transposeB() ? g.kmax() : g.n(), g.n(), 1f, 0f,
                            g.transposeB(), 1, 0, 0, 0, false);
                    if (i == 0) picked.merge(gemm.algorithm(shape) + " (m=" + p.m() + ", n=" + g.n() + ", k=" + p.k() + ")", 1, Integer::sum);
                    gemm.encode(e, as[i], b, cs[i], shape);
                    reads[i] = e.download(cs[i]);
                }
                try (var s = device.queue().submit(e)) {
                    if (!s.await(Duration.ofMinutes(1))) throw new IllegalStateException("timeout");
                    for (var r : reads) file.write(r.bytes());
                }
            }
        } finally {
            for (var buf : buffers) buf.close();
        }
    }

    static GpuBuffer buffer(GpuDevice device, long bytes, List<GpuBuffer> owned) {
        var b = device.allocate(new BufferDescriptor(bytes, EnumSet.of(BufferUsage.STORAGE, BufferUsage.TRANSFER_SOURCE,
                BufferUsage.TRANSFER_DESTINATION), Placement.PRIVATE));
        owned.add(b);
        return b;
    }

    static byte[] bytes(float[] values) {
        var buf = ByteBuffer.allocate(4 * values.length).order(ByteOrder.LITTLE_ENDIAN);
        buf.asFloatBuffer().put(values);
        return buf.array();
    }

    static List<Group> read(Path path) throws IOException {
        var buf = ByteBuffer.wrap(Files.readAllBytes(path)).order(ByteOrder.LITTLE_ENDIAN);
        byte[] magic = new byte[4]; buf.get(magic);
        if (!new String(magic).equals("GOS1")) throw new IOException("not a GOS1 operand set");
        var groups = new ArrayList<Group>();
        for (int g = buf.getInt(); g > 0; g--) {
            int kmax = buf.getInt(), n = buf.getInt(); boolean tb = buf.getInt() != 0;
            float[] b = new float[kmax * n]; buf.asFloatBuffer().get(b); buf.position(buf.position() + 4 * b.length);
            var products = new ArrayList<Product>();
            for (int p = buf.getInt(); p > 0; p--) {
                int m = buf.getInt(), k = buf.getInt();
                float[] a = new float[m * k]; buf.asFloatBuffer().get(a); buf.position(buf.position() + 4 * a.length);
                products.add(new Product(m, k, a));
            }
            groups.add(new Group(kmax, n, tb, b, products));
        }
        return groups;
    }
}
