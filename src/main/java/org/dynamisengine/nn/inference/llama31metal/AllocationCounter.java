package org.dynamisengine.nn.inference.llama31metal;

import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Proxy;
import java.util.Map;
import java.util.TreeMap;
import org.dynamisengine.gpu.api.compute.BufferDescriptor;
import org.dynamisengine.gpu.api.compute.GpuDevice;

/**
 * Phase 2b allocation counter (opt-in with {@code -Dexpresso.countAllocations=true}): wraps the engine's device so every
 * {@link GpuDevice#allocate} the engine and the kernel library make is counted, by buffer label. The decode-step gate
 * reads it before and after steady-state steps. Staging inside DynamisGPU's own upload and download paths is not counted.
 */
final class AllocationCounter {
    static final String PROPERTY = "expresso.countAllocations";
    private final Map<String, Long> byLabel = new TreeMap<>();
    private long total;

    static boolean enabled() { return Boolean.getBoolean(PROPERTY); }

    GpuDevice wrap(GpuDevice device) {
        return (GpuDevice) Proxy.newProxyInstance(GpuDevice.class.getClassLoader(), new Class<?>[] {GpuDevice.class}, (proxy, method, args) -> {
            if (method.getName().equals("allocate") && args != null && args.length == 1 && args[0] instanceof BufferDescriptor d) {
                synchronized (this) {
                    total++;
                    byLabel.merge(d.label() == null || d.label().isEmpty() ? "(unlabelled " + d.bytes() + " B)" : d.label(), 1L, Long::sum);
                }
            }
            try {
                return method.invoke(device, args);
            } catch (InvocationTargetException e) {
                throw e.getCause();
            }
        });
    }

    synchronized long total() { return total; }
    synchronized Map<String, Long> byLabel() { return new TreeMap<>(byLabel); }
    synchronized void reset() { total = 0; byLabel.clear(); }
}
