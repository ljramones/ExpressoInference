import java.nio.file.Path;
import org.dynamisengine.nn.inference.llama31metal.LlamaTokenizer;

/** Phase 5x Gate D on the packaged engine jar: load the tokenizer with whatever Burr jar is on the class path. */
public class PackagedPin {
    public static void main(String[] a) throws Exception {
        System.out.println("loaded Burr reports: " + org.dynamisengine.burr.Tokenizer.libraryVersion().orElse("(none)"));
        try {
            var t = LlamaTokenizer.load(Path.of(a[0]));
            System.out.println("LOADED: vocabulary " + t.vocabularySize() + ", 'Hello' -> " + java.util.Arrays.toString(t.encode("Hello", true, false)));
        } catch (IllegalStateException e) {
            System.out.println("REFUSED: " + e.getMessage());
        }
    }
}
