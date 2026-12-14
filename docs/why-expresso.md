# Why ExpressoInference: the technology behind a deterministic LLM engine

ExpressoInference runs large language models on your own machine and is built around a guarantee few engines make: **the same input produces the same output, bit for bit, every time**, on the same machine and software. The work now in progress extends that to batches, so that your output won't depend on what else the engine processes alongside it (§5 lists what is verified today and what is still to come). This page explains what that means, why it is hard, and what it takes to build an engine like this from scratch. No background in machine learning is assumed.

Figures on this page were measured in December 2026 on an Apple M4 Max (40-core GPU, 128 GB), running Llama 3.1 8B Instruct quantized to 4 bits (the `Q4_K_M` format). §7 notes the engine settings behind them.

---

## 1. What an inference engine actually does

A language model is, in the end, a very large file of numbers called **weights**. Llama 3.1 8B has about 8 billion of them. Compressed to about 4.9 bits each on average (most at 4.5 bits, some at 6.5), the part the engine reads for every token (everything except the token-embedding table, which is read one row at a time) is about **4.6 GB**.

Text is processed as **tokens**, pieces of words averaging about three-quarters of a word. Generating an answer works one token at a time:

1. The engine runs the current text through the model's 32 layers.
2. Out comes a score for every one of the 128,256 tokens in the vocabulary.
3. One token is chosen, appended to the text, and the process repeats.

**Every generated token requires reading all 4.6 GB of weights.** A 500-word answer means reading the model roughly 650 times.

The engine also keeps a running memory of the conversation, called the **KV cache**, so it doesn't recompute the past for every new token. For this model it grows by 128 KB per token. At a 32,000-token context, that is another 4.3 GB to read for every token generated.

The program that does all this, turning a file of weights and a prompt into text, is the **inference engine**. Its quality is measured in two numbers: how fast it reads your prompt, and how fast it writes the answer.

## 2. Why speed is hard: two different limits

The two halves of the job hit two different physical limits.

**Writing the answer (decode) is limited by memory.** Each token needs one full pass over the weights, and the arithmetic per byte is small. So the speed limit is how fast the chip can stream memory. The M4 Max reads at about 500 GB/s, so at a 4,000-token context:

> 4.6 GB of weights + 0.5 GB of KV cache, at ~500 GB/s ≈ 10.3 ms per token → **at most about 97 tokens per second**

Generating one token at a time, no engine can beat that number on this machine; it is the **memory floor**. (Speculative decoding, in §5, gets around it by checking several guessed tokens per pass over the weights.) A good engine reaches 80–90% of it. Everything between the floor and the real speed is overhead: kernels that don't stream memory at full rate, thousands of tiny GPU launches, and time the CPU spends organizing the work.

**Reading the prompt (prefill) is limited by arithmetic.** The whole prompt can be processed in parallel, hundreds of tokens at a time, so the weights are read once and reused. Now the bottleneck is raw multiply-adds: a 32,000-token prompt needs several hundred trillion of them. Here the engine has to keep the GPU's matrix units busy.

The pieces of GPU code that do this work are called **kernels**. A decode step in ExpressoInference launches about 420 of them, across 32 layers. Kernels tuned for one limit are wrong for the other, so an engine needs two families: memory-streaming kernels for decode and compute-dense kernels for prefill, plus a rule for which to use when.

## 3. The hidden problem: the same question, different answers

Computers store most numbers in **floating point**: a fixed number of significant digits plus an exponent. That makes rounding unavoidable, and rounding makes the **order of addition matter**.

Picture a calculator that keeps only three significant digits:

| Order | Steps | Result |
|---|---|---|
| (1000 + 4) + 4 | 1000 + 4 = 1004 → rounds to 1000; 1000 + 4 → 1000 | **1000** |
| 1000 + (4 + 4) | 4 + 4 = 8; 1000 + 8 = 1008 → rounds to 1010 | **1010** |

Same numbers, different order, different answer. GPUs do this at enormous scale: a single layer adds up thousands of products per output, split across thousands of threads. How the sum is split depends on the shape of the work: how many requests are processed together, how many tokens are in the batch, whether a speculative "draft and verify" mode is on. **Change the shape and you change the order, and so the result.**

Usually the difference is in the last digit. But a language model chooses each token from scores that can be very close, and every chosen token feeds into the next. One flipped token early on, and the rest of the answer goes somewhere else.

Most engines accept this. Their output for your request depends on requests that aren't yours.

## 4. Why determinism matters

For a casual chat, nobody notices. For anything where an answer has to be explained, checked or reproduced, it matters a great deal:

- **Testing and CI for LLM software.** With deterministic output, a test can compare against an exact expected answer. A changed answer then means the code or the model changed, not that the GPU was busier. No flaky tests, no tolerance thresholds to tune.
- **Debugging and incident replay.** A bad answer can be reproduced exactly from the model file, prompt and seed, then investigated step by step. This matters most in multi-agent systems, where one different token early on cascades into a completely different run.
- **Audit and compliance.** In regulated settings, you can store the inputs and regenerate exactly what the model said, months later.
- **Fair evaluation.** When comparing two prompts or two models, the comparison measures only the change you made, not run-to-run noise.
- **Safe caching.** If identical inputs always give identical outputs, results can be cached and replayed with confidence.

## 5. What ExpressoInference guarantees, and how

The core guarantee: **same model file, same prompt, same seed → same bits**, on the same device and software stack. Beyond that, the design commits to:

| Property | Meaning | Status (Dec 2026) |
|---|---|---|
| Repeatability | Run it twice, get identical output | Verified: engine output is byte-identical run to run, and every kernel is tested for it |
| Row invariance | A token's result doesn't depend on how many others are processed with it | Verified kernel by kernel for passes of 1–16 tokens. In the engine, the kernels that provide it are still opt-in until they become the default. Above 16 tokens, the commitment is narrower: the same input split into the same chunks gives the same bits |
| Batch invariance | Your output doesn't depend on other requests running alongside | Committed for passes of up to 16 tokens in total (the current phase's exit gate), within a configuration (below). Today, packing several sessions' prompts into one pass is checked against tolerances, not bit for bit; batched generation across sessions is a later phase |
| Speculation invariance | Turning speculative decoding on doesn't change the output | Designed in for prompt lookup: guessed tokens are checked with the same fixed-order kernels as plain generation, so output is identical with it on or off. With a draft model, output is identical within its configuration (below), however many guesses are accepted; identity with speculation off is there a fast exact guarantee. Both are later phases |
| Cross-device identity | Identical output on different GPUs | Through the dedicated "fast exact" mode, since 0.2.0. Its kernels match CPU references bit for bit on every GPU backend tested (Apple Metal, MoltenVK, and a software Vulkan GPU in CI), with one known gap: SiLU for inputs in about [−88.7, −87.3] on GPUs that flush subnormals (see the 0.2.0 release notes). Measured December 11: generation runs at 93% (4K context) and 98% (32K) of the default mode's speed, within the 15% it must stay within; prompt processing is 2.7× (4K) and 3.4× (32K) slower, a cost that is published rather than capped. Before 0.2.0, the guarantee was the same device with the same OS and driver build |

**Configurations.** In default mode, the engine chooses its matrix-product kernels by configuration, never by load. Plain generation of one stream uses a fixed-order kernel built for one token at a time, and so does speculation by prompt lookup, whose steps often find nothing to guess. When batching or a draft model is enabled (both later phases), passes reliably carry several tokens, so every pass will run on the GPU's matrix units, single tokens included. Within a configuration, your output doesn't depend on what else is running; between configurations, the output can differ. Fast exact mode will use one fixed order everywhere, so its output will be the same in every configuration.

**How it is enforced: a numerical contract.** Instead of letting each kernel pick whatever summation order is fastest, the project writes the order down. For each operation the contract specifies how sums are split, in what sequence partial results are combined, and where values are rounded. Each operation also has a **CPU twin**: a plain, slow reference implementation of exactly that order. Kernels in modes that promise cross-device identity must match their twin bit for bit, on every backend.

**A concrete example: splitting attention.** To choose each new token, the model compares it with every earlier token, and over a long context that is most of the work. A common speed-up, called split-K or flash-decoding, cuts the earlier tokens into chunks, processes the chunks in parallel, and then combines the partial results. That combining step is a floating-point sum, so its result depends on how many chunks there were. Many engines pick the number of chunks from how busy the GPU is or how many requests share the batch, so the same request can come out with different bits depending on what else is running. ExpressoInference's contract fixes the split plan from the context length alone: the same request always splits the same way and combines in the same order, whatever else the engine is doing. Changing the plan, even to make it faster, means a new version of the contract.

The tests are designed to be hard to fool:

- **Conformance on three GPU backends:** Apple Metal, MoltenVK (Vulkan on Mac), and lavapipe (a software Vulkan GPU used in CI). Wherever the contract fixes the order, kernels must match their CPU twin bit for bit.
- **Invariance tests** that split the same work in many different ways and require identical bits every time.
- **Planted faults:** deliberately broken kernels that the tests must catch, proving the tests can fail.
- **Accuracy gates** against an independent reference engine, so being consistent never comes at the cost of being correct.
- **Inventory checks** that every kernel a family emits is actually exercised by a test (for example, all 24 prompt-attention kernels).

Where the hardware itself fixes an order the contract can't control, such as the GPU's matrix units, that path is allowed only in modes that don't promise cross-device identity. Those kernels must still repeat bit for bit on the same device, stay invariant to how work is split, and match the reference within a tight tolerance. The trade-off is written down in the contract.

## 6. Built from scratch

ExpressoInference doesn't sit on PyTorch, llama.cpp or MLX at runtime. It is the top layer of a stack written in Java:

| Layer | What it does |
|---|---|
| **DynamisGPU** | The GPU runtime. It reaches native Metal through Java 25's Foreign Function & Memory API and a small Objective-C bridge, and Vulkan through LWJGL. Most kernels are written once in Slang and compiled for both; a few, such as the attention kernels adapted from llama.cpp and MLX, are written directly in Metal. |
| **Vectrix** | Math library, including the arithmetic of the quantized weight formats. |
| **DynamisMLKernels** | The GPU kernels: quantized matrix-vector and matrix-matrix products, attention, the sampler. This is where the numerical contract lives. |
| **ExpressoInference** | The engine: loads GGUF model files, manages the KV cache, runs prompt processing and generation. Today it runs on native Metal. |

Two sibling projects share these kernels without being part of the engine: **NNJava**, a neural-network framework for building and training models, and **NNJavaBridge**, an optional adapter that loads NNJava's Llama models into the engine with byte-identical results.

### Why Java

Choice of language for AI work is, in most cases, a matter of preference. The heavy work runs in GPU kernels whatever the host language: Python's speed comes from optimized C/C++ underneath it, and Rust, Go or C++ can each host an engine well.

What Java has lacked is a modern foundation. Most AI work in Java wraps native libraries through older mechanisms such as JNI, so Java developers get the machinery second-hand and none of the language's recent advances. This project is an attempt to close that gap: an AI stack built natively in modern Java, JDK 25, using its newest features where they do real work.


- **Direct native access.** The Foreign Function & Memory API (final since JDK 22) calls native code and manages memory outside the garbage-collected heap, with explicit lifetimes and no JNI glue. DynamisGPU drives Metal this way, through a small Objective-C bridge, and the engine memory-maps the model file with it.
- **Data modelled as data.** Records describe shapes, configurations, kernel plans and measurements as small immutable values throughout the stack. The GPU runtime also uses sealed types and pattern matching.
- **Concurrency.** Scoped values (final in JDK 25) already carry configuration through a call, such as the GPU kit's options and the math library's precision mode. Virtual threads (JDK 21) are available for serving many sessions without thread-pool machinery, and structured concurrency is in preview; the engine doesn't use them yet.
- **A runtime built for this.** Available as the engine grows, though not yet configured: low-pause generational garbage collection, compact object headers (a product feature since JDK 25), and an ahead-of-time cache for faster start-up. The Vector API (still incubating) gives portable SIMD, which the stack's CPU paths already use; the engine itself does its arithmetic on the GPU.
- **Tooling.** Java Flight Recorder can profile a running engine with little overhead.

The costs are real: Java's machine-learning ecosystem is small, which is why this stack builds its own kernels; the JIT needs warm-up, which an ahead-of-time cache can reduce; and the CPU SIMD paths depend on the incubating Vector API, which ties them to the JDK version.

### What it takes

Building it means solving, at every layer, problems that frameworks normally hide:

- **Reading compressed weights.** The 4-bit format packs weights into 256-value blocks with their own scales. Every kernel has to unpack them on the fly, fast, without breaking the contract's order.
- **Attention.** The step where each token looks back over the whole conversation. It uses a streaming technique (often called FlashAttention) that never holds the full table of scores in memory, plus a paged KV cache that lets conversations grow and fork: a fork shares its history's pages and copies only a page that is written.
- **Two kernel families and a routing rule.** Single tokens, short additions to a conversation and long prompts each run best on different kernels. Attention is chosen by the size of each request's own work, never by what else is running, so that choice can't leak into the bits. The matrix products of a pass are chosen by the pass's total size, which is why bit-exact batch invariance is committed for passes of up to 16 tokens, where every size runs the same kernel.
- **Measurement.** GPU timings swing by 10% or more as the chip changes clock speed and heats up. Every speed claim in this project comes from paired, interleaved runs with cool-downs, warm-up until two consecutive rounds agree within 1%, and "canary" kernels that flag a run where the whole GPU slowed down.

**Standing on shoulders.** Where a proven open-source kernel exists, the project measures it, adapts it to the contract and credits it rather than reinventing it. The decode attention kernel is adapted from llama.cpp, and the prompt attention kernel from Apple's MLX, both under the MIT licence and credited in DynamisMLKernels' `THIRD-PARTY-NOTICES`. Each adaptation is priced: the project measures exactly what each contract constraint costs before accepting it.

## 7. Where it stands

Measured on the same machine and model (llama.cpp reads the same GGUF file; MLX runs its own 4-bit conversion of the same model):

| | ExpressoInference | llama.cpp b12977 | MLX 0.32.5 |
|---|---:|---:|---:|
| Prompt, 32K tokens | **460 tok/s** | 392 | 533 |
| Prompt, 4K tokens | 719 tok/s | 807 | 888 |
| Generation, 4K context | 65 tok/s | 78 | 89 |
| Generation, 32K context | 42 tok/s | 47 | 50 |
| Same output regardless of batch | **Yes**, for passes of up to 16 tokens (since 0.2.0) | Not guaranteed | Not guaranteed |

*How these were measured.*
- **llama.cpp and MLX:** the December 9 baseline. llama.cpp b12977 (commit `1579b025`) was built from source; MLX 0.32.5 with mlx-lm 0.32.2 ran `mlx-community/Meta-Llama-3.1-8B-Instruct-4bit`.
- **ExpressoInference:** December 10, with the new attention kernels, switched on at the time by `-Dexpresso.attention=c24` (generation) and `-Dexpresso.prefill=c25` (prompts). They are the default since 0.2.0.
- **Prompt figures:** they use FP16 weight reconstruction for prompt processing. It is the default since 0.2.0 (`PrefillPrecision.FP16_RECONSTRUCTION`); 0.1.x needs the opt-in `PrefillPrecision.ALLOW_FP16_AT_512`. Fast exact mode prefills with the packed path and fixed-order attention instead: 2.7× slower at 4K and 3.4× at 32K (December 11).
- **Generation:** the figures above (December 10) were timed with a full row of 128,256 scores returned to the host after every token. Since 0.2.0, `generate()` picks each token on the GPU and reads back only the token, as llama-bench and MLX do. The scores come back only when the caller asks for them (`session.decode()`); reading them back costs under 1% (December 12).

ExpressoInference already processes long prompts faster than llama.cpp, and trails on generation. A breakdown of the generation step shows where the remaining time goes: small matrix products that don't yet stream memory at full speed, around 1.5 ms per token of tiny GPU launches that can be merged, and some attention overhead. Closing those is the current work.

**The next milestone is parity with llama.cpp; the target is parity with MLX, the fastest engine we've measured on Apple Silicon, while keeping every guarantee above.** Deterministic modes elsewhere have cost speed, or hold only within one tuned build. Being fast and deterministic at once is the point.

## 8. Glossary

- **Token.** A piece of text, roughly three-quarters of a word on average. Models read and write tokens.
- **Weights.** The numbers that make up a trained model. Llama 3.1 8B has about 8 billion.
- **Quantization.** Storing weights with fewer bits (here about 4.9 per weight on average instead of 16) to save memory and bandwidth, at a small cost in accuracy.
- **Kernel.** A small program that runs on the GPU, usually one operation such as a matrix product.
- **GEMV / GEMM.** Matrix-vector and matrix-matrix multiplication: the core arithmetic of a language model.
- **KV cache.** The engine's stored memory of the conversation so far, so the past isn't recomputed for each new token.
- **Prefill / decode.** Reading the prompt (many tokens at once, compute-limited) versus writing the answer (one token at a time, memory-limited).
- **Memory floor.** The fastest generation speed physically possible on a machine: the bytes each token must read, divided by the memory bandwidth.
- **Floating point.** The way computers store real numbers: a fixed number of significant digits plus an exponent, so results are rounded.
- **Determinism.** Same input, same output, exactly.
- **Batch invariance.** Your output doesn't change depending on how many other requests are processed alongside it.
- **Speculative decoding.** Guessing several tokens cheaply and checking them in one pass, to generate faster.
