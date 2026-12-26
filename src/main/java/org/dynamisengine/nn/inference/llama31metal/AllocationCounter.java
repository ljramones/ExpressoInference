package org.dynamisengine.nn.inference.llama31metal;

import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Proxy;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import org.dynamisengine.gpu.api.compute.BufferDescriptor;
import org.dynamisengine.gpu.api.compute.GpuDevice;
import org.dynamisengine.gpu.api.compute.PipelineDescriptor;

/**
 * Phase 2b allocation counter (opt-in with {@code -Dexpresso.countAllocations=true}): wraps the engine's device so every
 * {@link GpuDevice#allocate} the engine and the kernel library make is counted, by buffer label. The decode-step gate
 * reads it before and after steady-state steps. Staging inside DynamisGPU's own upload and download paths is not counted.
 * <p>
 * Phase 3 (eager pipelines): it also records every {@link GpuDevice#pipeline} (entry point, specialization, the time the
 * call took, and how many command encoders the device had opened before it), so a test can tell which step created a
 * pipeline: each step of a pass opens one encoder.
 */
final class AllocationCounter {
    static final String PROPERTY = "expresso.countAllocations";
    private final Map<String, Long> byLabel = new TreeMap<>();
    private long total;

    /** One pipeline creation: its kernel, the encoders opened before it since the last reset, and the call's duration. */
    record Creation(String kernel, long encodersBefore, long nanos) {
        @Override public String toString() { return kernel + " @encoder " + encodersBefore + String.format(" %.2f ms", nanos / 1e6); }
    }
    private final List<Creation> creations = new ArrayList<>();
    private long encoders;

    static boolean enabled() { return Boolean.getBoolean(PROPERTY); }

    GpuDevice wrap(GpuDevice device) {
        return (GpuDevice) Proxy.newProxyInstance(GpuDevice.class.getClassLoader(), new Class<?>[] {GpuDevice.class}, (proxy, method, args) -> {
            if (method.getName().equals("allocate") && args != null && args.length == 1 && args[0] instanceof BufferDescriptor d) {
                synchronized (this) {
                    total++;
                    byLabel.merge(d.label() == null || d.label().isEmpty() ? "(unlabelled " + d.bytes() + " B)" : d.label(), 1L, Long::sum);
                }
            }
            if (method.getName().equals("encoder") && (args == null || args.length == 0)) {
                synchronized (this) { encoders++; }
            }
            boolean pipeline = method.getName().equals("pipeline") && args != null && args.length == 1 && args[0] instanceof PipelineDescriptor;
            long start = System.nanoTime();
            try {
                return method.invoke(device, args);
            } catch (InvocationTargetException e) {
                throw e.getCause();
            } finally {
                if (pipeline) {
                    var d = (PipelineDescriptor) args[0];
                    long nanos = System.nanoTime() - start;
                    synchronized (this) { creations.add(new Creation(d.entryPoint() + (d.specialization().isEmpty() ? "" : d.specialization()), encoders, nanos)); }
                }
            }
        });
    }

    synchronized long total() { return total; }
    synchronized Map<String, Long> byLabel() { return new TreeMap<>(byLabel); }
    /** The pipelines created since the last reset, in order. */
    synchronized List<Creation> pipelines() { return List.copyOf(creations); }
    /** Command encoders opened since the last reset. */
    synchronized long encoders() { return encoders; }
    synchronized void reset() { total = 0; byLabel.clear(); creations.clear(); encoders = 0; }
}
