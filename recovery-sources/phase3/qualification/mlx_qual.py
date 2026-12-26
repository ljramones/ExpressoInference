"""Phase 3 qualification, MLX (the maintainer's approved protocol, 2026-12-14 17:25): one fresh process, one request,
exit. From the probe's mlx_fresh.py (itself benchmark.py with the warm-up dropped).

`mlx_lm generate` stops at an end-of-sequence token and can't ignore it, so this runs mlx_lm's own stream_generate
directly, as benchmark.py does:
  - mx.random.seed(0) before load; load() with benchmark.py's options;
  - the tokenizer's EOS ids emptied (benchmark.py), so generation never stops early: exactly --generation-tokens tokens;
  - the default sampler, which is greedy (argmax);
  - the prompt is the campaign's token-id file, passed as a list of ints: mlx_lm adds no BOS and applies no chat
    template, so the prompt is exactly those ids (BOS first);
  - prefill_step_size 2048 (generate_step's default).
Figures are mlx_lm's own: prompt_tps and generation_tps from the final GenerationResponse, the prompt token count it
reports (prompt_tokens), and generation_tokens. Each yield is stamped, for per-token gaps and the complete-request time.

usage: python mlx_qual.py --model DIR --ids IDS.txt -g 128 --out RESULT.json   (pinned venv; HF_HUB_OFFLINE=1)
"""
import argparse
import hashlib
import json
import statistics
import sys
import time

t_process = time.time()
import mlx.core as mx  # noqa: E402
import mlx_lm  # noqa: E402
from mlx_lm import load, stream_generate  # noqa: E402

EOG = (128001, 128008, 128009)


def sha(ids):
    return hashlib.sha256(','.join(str(int(t)) for t in ids).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--ids', required=True)
    ap.add_argument('-g', '--generation-tokens', type=int, default=128)
    ap.add_argument('--prefill-step-size', type=int, default=2048)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    prompt = [int(x) for x in open(a.ids).read().split()]
    perf0, wall0 = time.perf_counter(), time.time()

    def epoch_ms(perf):
        return round((wall0 + (perf - perf0)) * 1000, 3)

    mx.random.seed(0)   # as benchmark.py: before load
    t_load = time.perf_counter()
    model, tokenizer, config = load(a.model, return_config=True, tokenizer_config={'trust_remote_code': True},
                                    model_config={'quantize_activations': False})
    load_s = time.perf_counter() - t_load
    tokenizer._eos_token_ids = {}   # as benchmark.py: never stop early
    stamps, tokens = [], []
    last = None
    start = time.perf_counter()
    for r in stream_generate(model, tokenizer, prompt, max_tokens=a.generation_tokens, prefill_step_size=a.prefill_step_size):
        stamps.append(time.perf_counter())
        tokens.append(int(r.token))
        last = r
    end = time.perf_counter()
    gaps = [(stamps[i] - stamps[i - 1]) * 1000 for i in range(1, len(stamps))]
    res = dict(engine='mlx', protocol='fresh process, one stream_generate, no warm-up, greedy, EOS ids emptied',
               model=a.model, mlx_lm=mlx_lm.__version__, mlx=getattr(mx, '__version__', None),
               prompt_ids_file=a.ids, prompt_len_given=len(prompt), prompt_sha256=sha(prompt),
               prompt_tokens=last.prompt_tokens if last else None,
               generation_tokens=last.generation_tokens if last else None, yields=len(tokens),
               tokens=tokens, tokens_sha256=sha(tokens), eog_in_tokens=sum(1 for t in tokens if t in EOG),
               prefill_step_size=a.prefill_step_size, finish_reason=last.finish_reason if last else None,
               process_start_epoch_ms=round(t_process * 1000, 3), load_s=round(load_s, 3),
               request_start_epoch_ms=epoch_ms(start), first_token_epoch_ms=epoch_ms(stamps[0]) if stamps else None,
               last_token_epoch_ms=epoch_ms(stamps[-1]) if stamps else None, request_ms=round((end - start) * 1000, 3),
               ttft_ms=round((stamps[0] - start) * 1000, 3) if stamps else None,
               prompt_tps=last.prompt_tps if last else None, generation_tps=last.generation_tps if last else None,
               gap_p50_ms=round(statistics.median(gaps), 4) if gaps else None,
               gap_mean_ms=round(statistics.fmean(gaps), 4) if gaps else None,
               gap_p50_first127_ms=round(statistics.median(gaps[:127]), 4) if gaps else None,
               peak_memory_gb=last.peak_memory if last else None, gaps_ms=[round(g, 4) for g in gaps])
    with open(a.out, 'w') as f:
        json.dump(res, f)
    print(f'MLX_QUAL prompt_tokens={res["prompt_tokens"]} generation_tokens={res["generation_tokens"]} yields={len(tokens)} '
          f'prompt_tps={res["prompt_tps"]} generation_tps={res["generation_tps"]} gap_p50_ms={res["gap_p50_ms"]}')


if __name__ == '__main__':
    sys.exit(main())
