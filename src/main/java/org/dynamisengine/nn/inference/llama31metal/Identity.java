package org.dynamisengine.nn.inference.llama31metal;

import java.io.IOException;
import java.io.InputStream;
import java.io.UncheckedIOException;
import java.net.URISyntaxException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HexFormat;
import java.util.List;
import java.util.Map;
import java.util.Properties;
import java.util.TreeMap;
import java.util.TreeSet;
import java.util.jar.JarFile;
import java.util.regex.Pattern;
import java.util.stream.Stream;
import org.dynamisengine.gpu.api.compute.GpuDevice;
import org.dynamisengine.gpu.api.compute.kit.DeviceFingerprint;

/**
 * Phase 3·O: the identities a {@link Receipt} names, read from what the process already has: the jars on its class path
 * (their Maven descriptors and the kernel library's shader resources), the engine's own version resource, the system
 * properties, the OS's version file and the device's reported adapter and capabilities. Nothing here runs a kernel or
 * reads a GPU buffer. Each value is computed once, when a receipt first asks for it, never inside a step.
 */
final class Identity {
    private Identity() {}

    /** The numeric contract the engine implements (DynamisMLKernels 0.2.x: contract v2). */
    static final String CONTRACT = "v2";
    /** System-property prefixes that select kernels or routes: the engine's, the kernel library's and the runtime's. */
    static final List<String> FLAG_PREFIXES = List.of("expresso.", "dynamismlkernels.", "dynamisgpu.");
    /** Shader resources: the jar entries the shader manifest hashes (.metal, .spv, .properties), as the bits gates do. */
    private static final List<String> SHADER_SUFFIXES = List.of(".metal", ".spv", ".properties");
    static final String UNKNOWN = "unknown";

    private static final class Versions {
        static final String ENGINE = engine("version");
        static final String TOKENIZER_PIN = engine("tokenizer.library.version");
        static final String KERNELS = mavenVersion(org.dynamisengine.nn.gpu.primitives.QuantizedGemm.class, "org.dynamisengine", "dynamis-ml-kernels-gpu");
        static final String RUNTIME = mavenVersion(GpuDevice.class, "org.dynamisengine", "dynamis-gpu-api");
        static final String MANIFEST = shaderManifest(org.dynamisengine.nn.gpu.primitives.QuantizedGemm.class);
        static final String OS_BUILD = osBuild(Path.of("/System/Library/CoreServices/SystemVersion.plist"));
    }

    static String engineVersion() { return Versions.ENGINE; }
    /** Phase 5x: the Burr version the engine was built against (the pom's {@code burr.version}); unknown outside Maven. */
    static String tokenizerLibraryPin() { return Versions.TOKENIZER_PIN; }
    static String kernelLibraryVersion() { return Versions.KERNELS; }
    static String gpuRuntimeVersion() { return Versions.RUNTIME; }
    static String shaderManifestDigest() { return Versions.MANIFEST; }
    static String osBuild() { return Versions.OS_BUILD; }

    /** A value of the build-filtered resource (the engine's version, the Burr pin); unknown if it wasn't filtered (built outside Maven). */
    private static String engine(String key) {
        try (InputStream in = Identity.class.getResourceAsStream("expresso-inference.properties")) {
            if (in == null) return UNKNOWN;
            var p = new Properties();
            p.load(in);
            String v = p.getProperty(key, UNKNOWN).trim();
            return v.isEmpty() || v.contains("${") ? UNKNOWN : v;
        } catch (IOException e) {
            return UNKNOWN;
        }
    }

    /** Where {@code anchor} was loaded from (a jar or a class directory), or null. */
    static Path codeSource(Class<?> anchor) {
        try {
            var source = anchor.getProtectionDomain().getCodeSource();
            if (source == null || source.getLocation() == null) return null;
            return Path.of(source.getLocation().toURI());
        } catch (URISyntaxException | RuntimeException e) {
            return null;
        }
    }

    /** The version in the Maven descriptor of the jar that holds {@code anchor}; unknown outside a packaged jar. */
    static String mavenVersion(Class<?> anchor, String group, String artifact) {
        Path at = codeSource(anchor);
        if (at == null) return UNKNOWN;
        String entry = "META-INF/maven/" + group + "/" + artifact + "/pom.properties";
        try {
            var p = new Properties();
            if (Files.isDirectory(at)) {
                Path file = at.resolve(entry);
                if (!Files.isRegularFile(file)) return UNKNOWN;
                try (var in = Files.newInputStream(file)) { p.load(in); }
            } else {
                try (var jar = new JarFile(at.toFile())) {
                    var e = jar.getJarEntry(entry);
                    if (e == null) return UNKNOWN;
                    try (var in = jar.getInputStream(e)) { p.load(in); }
                }
            }
            return p.getProperty("version", UNKNOWN).trim();
        } catch (IOException | RuntimeException e) {
            return UNKNOWN;
        }
    }

    /** The shader manifest digest of the jar or class directory that holds {@code anchor}; unknown if unreadable. */
    static String shaderManifest(Class<?> anchor) {
        Path at = codeSource(anchor);
        if (at == null) return UNKNOWN;
        try {
            return shaderManifest(at);
        } catch (IOException | UncheckedIOException e) {
            return UNKNOWN;
        }
    }

    /**
     * {@code shader_manifest.py}'s digest: every entry ending in .metal, .spv or .properties outside META-INF/, as
     * "sha256-hex, two spaces, name, newline" lines sorted by name, then the SHA-256 of their UTF-8 concatenation.
     */
    static String shaderManifest(Path jarOrDirectory) throws IOException {
        var lines = new TreeMap<String, String>();
        if (Files.isDirectory(jarOrDirectory)) {
            try (Stream<Path> files = Files.walk(jarOrDirectory)) {
                for (Path f : (Iterable<Path>) files.filter(Files::isRegularFile)::iterator) {
                    String name = jarOrDirectory.relativize(f).toString().replace('\\', '/');
                    if (shader(name)) lines.put(name, sha256(Files.readAllBytes(f)));
                }
            }
        } else {
            try (var jar = new JarFile(jarOrDirectory.toFile())) {
                for (var e : (Iterable<java.util.jar.JarEntry>) jar.stream()::iterator) {
                    if (e.isDirectory() || !shader(e.getName())) continue;
                    try (var in = jar.getInputStream(e)) { lines.put(e.getName(), sha256(in.readAllBytes())); }
                }
            }
        }
        var text = new StringBuilder();
        lines.forEach((name, hash) -> text.append(hash).append("  ").append(name).append('\n'));
        return sha256(text.toString().getBytes(StandardCharsets.UTF_8));
    }

    private static boolean shader(String name) {
        return !name.startsWith("META-INF/") && SHADER_SUFFIXES.stream().anyMatch(name::endsWith);
    }

    private static final Pattern BUILD = Pattern.compile("<key>ProductBuildVersion</key>\\s*<string>([^<]+)</string>");

    /** macOS's build (ProductBuildVersion) from its SystemVersion.plist; unknown elsewhere. */
    static String osBuild(Path plist) {
        try {
            return Files.isRegularFile(plist) ? parseBuild(Files.readString(plist)) : UNKNOWN;
        } catch (IOException | RuntimeException e) {
            return UNKNOWN;
        }
    }

    static String parseBuild(String plist) {
        var m = BUILD.matcher(plist);
        return m.find() ? m.group(1).trim() : UNKNOWN;
    }

    /** The system properties under {@link #FLAG_PREFIXES}, sorted: the flags that select kernels and routes. */
    static Map<String, String> flags(Properties properties) {
        var out = new TreeMap<String, String>();
        for (String key : properties.stringPropertyNames()) {
            if (FLAG_PREFIXES.stream().anyMatch(key::startsWith)) out.put(key, properties.getProperty(key));
        }
        return out;
    }

    /**
     * The device as DynamisGPU's kit profiles it ({@link DeviceFingerprint}: backend, cores, SIMD widths, group limits,
     * shader features, the key DynamisMLKernels selects its routes by), with the adapter's name and id.
     */
    static String device(GpuDevice device) {
        var adapter = device.adapter();
        var f = DeviceFingerprint.of(device);
        return adapter.name() + " (" + adapter.id() + "); backend " + f.backend() + ", " + f.coreCount() + " cores, SIMD "
                + f.minSubgroupSize() + "-" + f.maxSubgroupSize() + ", " + f.maxGroupThreads() + " threads/group, "
                + f.maxGroupSharedBytes() + " B group memory, features " + new TreeSet<>(f.shaderFeatures());
    }

    static String sha256(byte[] bytes) {
        return HexFormat.of().formatHex(digest().digest(bytes));
    }

    /** SHA-256 of token IDs as little-endian int32. */
    static String sha256(int[] ids) {
        var b = ByteBuffer.allocate(4 * ids.length).order(ByteOrder.LITTLE_ENDIAN);
        for (int id : ids) b.putInt(id);
        return sha256(b.array());
    }

    static MessageDigest digest() {
        try {
            return MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException("SHA-256 is required of every Java platform", e);
        }
    }
}
