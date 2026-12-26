"""Phase 3 slow-state probe, MLX with no warm-up (the maintainer, 2026-12-14 10:00): a genuinely fresh prefill followed
directly by decode, one request per process.

mlx_lm.benchmark runs a whole untimed request first (prefill + decode), then each trial as a fresh stream_generate. This
script keeps everything else of benchmark.py (mx.random.seed(0) before load, load() with the same options, EOS ids
emptied so generation never stops early, the same random prompt: randint over the vocabulary, one row of P tokens, and
prefill_step_size 2048) and runs ONE stream_generate with no warm-up. Each token's yield is stamped (perf_counter and
wall epoch ms), so per-token latency is recorded; 1,024-token requests work the same way.

Figures: mlx_lm's own prompt_tps and generation_tps (the final response's, as benchmark.py prints them: generated tokens
over the time since the first token), plus the per-token gaps (token i's yield minus token i-1's) and their median.
The default sampler is greedy, so the token ids (hashed) must repeat across processes.

usage: python mlx_fresh.py --model DIR -p 4096 -g 128 --out RESULT.json   (with the pinned venv; HF_HUB_OFFLINE=1)
"""
import argparse
import hashlib
import json
import statistics
import struct
import sys
import time

t_process = time.time()
import mlx.core as mx  # noqa: E402
import mlx_lm  # noqa: E402
from mlx_lm import load, stream_generate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('-p', '--prompt-tokens', type=int, default=4096)
    ap.add_argument('-g', '--generation-tokens', type=int, default=128)
    ap.add_argument('--prefill-step-size', type=int, default=2048)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    perf0, wall0 = time.perf_counter(), time.time()

    def epoch_ms(perf):
        return round((wall0 + (perf - perf0)) * 1000, 3)

    mx.random.seed(0)   # as benchmark.py: before load
    t_load = time.perf_counter()
    model, tokenizer, config = load(a.model, return_config=True, tokenizer_config={'trust_remote_code': True},
                                    model_config={'quantize_activations': False})
    load_s = time.perf_counter() - t_load
    tokenizer._eos_token_ids = {}   # as benchmark.py: never stop early
    vocab = config.get('vocab_size') or config['text_config']['vocab_size']
    prompt = mx.random.randint(0, vocab, (1, a.prompt_tokens)).tolist()[0]
    stamps, tokens = [], []
    last = None
    start = time.perf_counter()
    for r in stream_generate(model, tokenizer, prompt, max_tokens=a.generation_tokens, prefill_step_size=a.prefill_step_size):
        stamps.append(time.perf_counter())
        tokens.append(int(r.token))
        last = r
    end = time.perf_counter()
    gaps = [(stamps[i] - stamps[i - 1]) * 1000 for i in range(1, len(stamps))]
    digest = hashlib.sha256(b''.join(struct.pack('<i', t) for t in tokens)).hexdigest()[:16]
    pdigest = hashlib.sha256(b''.join(struct.pack('<i', t) for t in prompt)).hexdigest()[:16]
    res = dict(engine='mlx', protocol='fresh: no warm-up, one stream_generate per process', model=a.model,
               mlx_lm=mlx_lm.__version__, mlx=mx.__version__ if hasattr(mx, '__version__') else None,
               prompt_tokens=a.prompt_tokens, generation_tokens=len(tokens), prefill_step_size=a.prefill_step_size,
               prompt_hash=pdigest, tokens_hash=digest, tokens_hash_128=hashlib.sha256(
                   b''.join(struct.pack('<i', t) for t in tokens[:128])).hexdigest()[:16],
               process_start_epoch_ms=round(t_process * 1000, 3), load_s=round(load_s, 3),
               request_start_epoch_ms=epoch_ms(start), first_token_epoch_ms=epoch_ms(stamps[0]) if stamps else None,
               last_token_epoch_ms=epoch_ms(stamps[-1]) if stamps else None, request_s=round(end - start, 4),
               ttft_ms=round((stamps[0] - start) * 1000, 3) if stamps else None,
               prompt_tps=last.prompt_tps if last else None, generation_tps=last.generation_tps if last else None,
               gap_p50_ms=round(statistics.median(gaps), 4) if gaps else None,
               gap_mean_ms=round(statistics.fmean(gaps), 4) if gaps else None,
               gap_p50_first127_ms=round(statistics.median(gaps[:127]), 4) if gaps else None,
               peak_memory_gb=last.peak_memory if last else None,
               token_epoch_ms=[epoch_ms(s) for s in stamps], gaps_ms=[round(g, 4) for g in gaps])
    with open(a.out, 'w') as f:
        json.dump(res, f)
    print(f'MLX_FRESH prompt_tps={res["prompt_tps"]:.3f}, generation_tps={res["generation_tps"]:.3f}, '
          f'gap_p50_ms={res["gap_p50_ms"]}, tokens={len(tokens)}, hash={digest}')


if __name__ == '__main__':
    sys.exit(main())
