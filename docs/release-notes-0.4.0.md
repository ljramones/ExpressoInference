# ExpressoInference 0.4.0

**The tokenizer moves to the shared library Burr 0.1.0. Token IDs and outputs are unchanged** (Phase 5x). EI, NNJava and
later consumers now share one tokenizer, so a model sees the same token IDs in every Dynamis product.

- **The evidence for the IDs:** the original 4K and 32K prompt text, encoded through this release's tokenizer, gives
  every ID of the frozen ledgers (4,224 and 32,896) at the prefill boundary. Burr's released conformance suite and EI's
  llama.cpp oracle pass through the engine's tokenizer (2,660 encodes, 5,320 decodes, 128,256 token pieces per display
  mode). A differential fuzz against 0.3.0's tokenizer (seeded; random and adversarial text, lone surrogates, long runs,
  mixed scripts, special-token lookalikes; four option sets; both display modes) made 2,682,288 comparisons and found
  no difference.
- **The evidence for the bits:** TO FILL at the release build: the four frozen captures on this release's jar (4K and
  32K, default and fast exact mode), 28 of 28 logit files byte-identical, through the text-driven capture. The same
  captures were byte-identical on the 5x candidate on 2026-12-16.
- **Tokenizer speed (Gate E, CPU, protocol v2):** TO FILL from the approved timing run: tokenizer creation, 4K and 32K
  encode, decode; 0.4.0 against 0.3.0.
- Decode and prompt processing on the GPU are unchanged from 0.3.0 (no GPU code changed); this release was not re-timed
  for them. See the [0.3.0 notes](release-notes-0.3.0.md).

## What changed

- **`LlamaTokenizer` delegates to Burr** (`org.dynamisengine:burr:0.1.0`). Its public methods are unchanged. The engine
  still validates the GGUF tokenizer profile and its flags, builds Burr's definition from the validated metadata and
  refuses a Burr jar that reports a version other than the one it was built against (`Burr tokenizer library X is
  loaded; the engine pins 0.1.0`).
- **The receipt adds three fields:** `tokenizer.library.version` (the Burr version actually loaded),
  `tokenizer.definition.schema` (`burr.llama31-bpe.v1`) and `tokenizer.definition.sha256` (Burr's definition identity,
  independent of metadata order). `tokenizer.sha256` keeps its 0.3.0 meaning (the GGUF `tokenizer.*` metadata in file
  order, without the chat template); the two digests never compare. For the qualified model:
  `tokenizer.sha256` `e7d3803f…`, `tokenizer.definition.sha256` `18dce9a1…`.
- **The capture driver's text path** (`scripts/checkpoint.py --text-sources DIR`): the prompt comes from the original
  text through the engine's tokenizer, and every ID is checked against the frozen ledger before the model opens; the
  verified prompt goes to prefill. `--refuse-at N` checks that a wrong ID stops the run before the model opens.
  Without these options the saved-ID run is unchanged.

## Compatibility

- **Public API:** `Receipt` gains three components, before `chatTemplateDigest`. Code that constructs a `Receipt` or
  deconstructs it with a record pattern must change; `toText()` adds three keys. Everything else is unchanged. This is
  why the version is 0.4.0.
- **A new runtime dependency:** Burr 0.1.0. Maven resolves it transitively; install its bundle before the engine's.

## Install

The runtime is six bundles, each checked by SHA-256 (`.github/scripts/install-bundles.sh` installs the first five):

| Bundle | SHA-256 |
|---|---|
| `dynamis-parent-1.0.1-maven.zip` | `255cb285…` |
| `vectrix-5.0.0-maven.zip` | `b68f1539…` |
| `dynamisgpu-2.1.0-maven.zip` | `19936979…` |
| `dynamis-ml-kernels-0.2.1-maven.zip` | `b1542ff3…` |
| `burr-0.1.0-maven.zip` | `32ccabd0…` |
| `expresso-inference-0.4.0-maven.zip` | TO FILL at the release build |

## Verification

- TO FILL at the release build: the four frozen captures on this release's jar, 28 of 28; the Gate E refusals (wrong IDs
  at 4K 0, 4095, 4160 and 32K 32767 stop before the model opens; prefill never called); the six-bundle install into an
  empty Maven repository; Burr's published files byte-identical to the qualified ones (runtime jar `a27bd38f…`).
- Phase 5x gates A–E on Burr 0.1.0's staged bytes (2026-12-16): A, every ledger ID through the text path; B, Burr's
  conformance suite and the llama.cpp oracle through the adapter; C, the four live captures byte-identical; D, the
  packaged engine loads Burr 0.1.0 and refuses another version, a jar without one and a wrong definition identity; E,
  wrong IDs refused before execution, and the saved-ID run still byte-identical.
- 0.3.0 remains the rollback release.
