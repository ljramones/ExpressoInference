package org.dynamisengine.nn.inference.llama31metal;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.BitSet;

/**
 * A device logit bias and mask for {@link LlamaModel.Session#generate(int[], int, double, long, LogitBias, int...)}
 * (Phase 2b; contract v2 C2.7, which Phase 8's structured output builds on).
 *
 * <p>C2.7's order: the bias is added to the raw logits, then masked tokens become -inf, before the sampler scales by 1/T.
 * The engine does this as one addition, fl(l + b), with b = -inf at masked tokens and the bias elsewhere. A token with no
 * bias gets -0.0, the neutral value: x + (-0.0) = x for every x, where +0.0 would turn a logit of -0.0 into +0.0. For finite
 * logits fl(l + b) equals C2.7's order bit for bit, so the engine checks the logits finite at every biased draw, in every
 * build, and refuses the step otherwise. A bias of NaN or +inf is refused here; -inf is allowed and acts as a mask.
 */
public final class LogitBias {
    private final float[] values;   // b: -inf at masked tokens, else the bias or -0.0
    private final float[] bias;     // the bias as given (null: none)
    private final BitSet masked;
    private byte[] device;

    private LogitBias(float[] bias, BitSet masked) {
        if (bias != null) {
            if (bias.length != MetalGraph.VOCAB) throw new IllegalArgumentException("A bias needs one value per token: " + MetalGraph.VOCAB);
            for (int i = 0; i < bias.length; i++)
                if (Float.isNaN(bias[i]) || bias[i] == Float.POSITIVE_INFINITY)
                    throw new IllegalArgumentException("Token " + i + " has bias " + bias[i] + ": NaN and +inf are refused");
        }
        if (masked != null && masked.length() > MetalGraph.VOCAB) throw new IllegalArgumentException("Mask beyond the vocabulary");
        this.bias = bias == null ? null : bias.clone();
        this.masked = masked == null ? new BitSet() : (BitSet) masked.clone();
        values = new float[MetalGraph.VOCAB];
        boolean open = false;
        for (int i = 0; i < values.length; i++) {
            values[i] = this.masked.get(i) ? Float.NEGATIVE_INFINITY : this.bias == null ? -0.0f : this.bias[i];
            open |= values[i] != Float.NEGATIVE_INFINITY;
        }
        if (!open) throw new IllegalArgumentException("Every token is masked");
    }

    /** A bias (one value per token, NaN and +inf refused) and a mask (masked tokens become -inf); either may be null. */
    public static LogitBias of(float[] bias, BitSet masked) { return new LogitBias(bias, masked); }

    /** Only a mask. */
    public static LogitBias mask(BitSet masked) { return new LogitBias(null, masked); }

    /** Only a bias. */
    public static LogitBias bias(float[] bias) { return new LogitBias(bias, null); }

    /**
     * C2.7's order on the host, as the contract states it: fl(l + bias) (no bias: l), then -inf at masked tokens. The
     * reference that the device draw is gated against.
     */
    public float[] apply(float[] logits) {
        if (logits.length != MetalGraph.VOCAB) throw new IllegalArgumentException("logits width");
        float[] out = new float[logits.length];
        for (int i = 0; i < out.length; i++) out[i] = bias == null ? logits[i] : logits[i] + bias[i];
        for (int i = masked.nextSetBit(0); i >= 0; i = masked.nextSetBit(i + 1)) out[i] = Float.NEGATIVE_INFINITY;
        return out;
    }

    /** b as the device reads it, little-endian FP32. */
    byte[] deviceBytes() {
        if (device == null) {
            var bytes = ByteBuffer.allocate(4 * values.length).order(ByteOrder.LITTLE_ENDIAN);
            bytes.asFloatBuffer().put(values);
            device = bytes.array();
        }
        return device;
    }

    /** The device vector b, for tests. */
    float[] values() { return Arrays.copyOf(values, values.length); }
}
