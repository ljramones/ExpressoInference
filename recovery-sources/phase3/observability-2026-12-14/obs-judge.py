"""Fail-closed judge for the Phase 3 observability slice's GPU checks (obs-gpu-checks.sh; the maintainer, 2026-12-14 18:20).

Every check that can't be evaluated is a failure: a missing file or directory, an unparsable report or line, a nonzero
exit code, a count that isn't the expected one. Each subcommand prints its findings and a last line "<NAME> PASS" or
"<NAME> FAIL: n"; it exits 0 only on PASS.

  classpath CPFILE M2                 both DynamisMLKernels jars on the engine's runtime class path come from M2
  bits OUT ARM FLAGS                  the four frozen captures, one checkpoint run per mode and depth (ARM: on or off):
                                      every run exited 0, its JVM picked up exactly "-Dexpresso.metrics=<on: true, off:
                                      false>" plus FLAGS (the run's own process.log), and all 28 logits files are
                                      byte-identical to the captures (missing = failure)
  tests REPORTS CLASS                 CLASS's surefire report: tests > 0, no failure, error or skip
  receipts DIR MANIFEST               the bits test's receipts (default and fast exact): the shader manifest the engine
                                      computed equals MANIFEST (shader_manifest.py's), the model digest is the fixture's
  overhead DIR                        overhead.properties and runs.csv: the overhead recomputed from runs.csv (median over
                                      pairs of on/off median inter-token time, minus 1) equals the file's and is < 0.005;
                                      every run drew the same number of tokens, at least 64 steps
  final OUT FLAGS MANIFEST M2 PART... re-runs the checks for the parts from OUT's files and the exit codes in
                                      OUT/status.txt, and gives the verdict

Usage: obs-judge.py SUBCOMMAND ARG...
"""
import csv
import re
import statistics
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

FIX = Path.home() / 'actions-runner/fixtures/expresso'
MODEL_SHA256 = '667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29'
EXPECT_CAPTURES = 28
LIMIT = 0.005
MIN_STEPS = 64


def verdict(name, fails, lines=()):
    for line in lines:
        print(line)
    for f in fails:
        print(f'failed: {f}')
    print(f'{name} PASS' if not fails else f'{name} FAIL: {len(fails)}')
    return 0 if not fails else 1


def classpath(cpfile, m2):
    fails = []
    cp = Path(cpfile)
    if not cp.is_file() or not cp.read_text().strip():
        return verdict('CLASSPATH', [f'no runtime class path {cp}'])
    jars = cp.read_text().strip().split(':')
    dmk = [j for j in jars if 'dynamis-ml-kernels' in j]
    if len(dmk) != 2:
        fails.append(f'{len(dmk)} DynamisMLKernels jars, not 2: {dmk}')
    for j in dmk:
        if not j.startswith(str(Path(m2).resolve()) + '/') and not j.startswith(m2.rstrip('/') + '/'):
            fails.append(f'not from {m2}: {j}')
        if not Path(j).is_file():
            fails.append(f'missing jar {j}')
    return verdict('CLASSPATH', fails, [f'DynamisMLKernels: {j}' for j in dmk])


def bits_checks(out, arm, flags):
    out = Path(out)
    fails, lines = [], []
    if arm not in ('on', 'off'):
        return [f'arm {arm!r} is not on or off'], lines
    want_opts = ' '.join(['-Dexpresso.metrics=' + ('true' if arm == 'on' else 'false')] + flags.split())
    if not out.is_dir():
        return [f'missing directory {out}'], lines
    n = same = 0
    for mode in ('default', 'fast-exact'):
        for d in ('4k', '32k'):
            run = out / f'{mode}-{d}'
            rc_file = out / f'{mode}-{d}.rc'
            if not rc_file.is_file():
                fails.append(f'{mode} {d}: no exit code file {rc_file}')
            else:
                rc = rc_file.read_text().strip()
                if rc != '0':
                    fails.append(f'{mode} {d}: checkpoint exit {rc!r}')
            log = run / 'process.log'
            opts = want_opts + (' -Dexpresso.numeric=fast-exact' if mode == 'fast-exact' else '')
            if not log.is_file():
                fails.append(f'{mode} {d}: no process.log')
            else:
                picked = [l.strip() for l in log.read_text(errors='replace').splitlines() if l.startswith('Picked up JAVA_TOOL_OPTIONS:')]
                got = [p.split(':', 1)[1].split() for p in picked]
                if not got or any(sorted(g) != sorted(opts.split()) for g in got):
                    fails.append(f'{mode} {d}: JVM options {picked or "none"}, not {opts!r}')
            cap = FIX / f'{d}-engine-v2{"-fast-exact" if mode == "fast-exact" else ""}'
            files = sorted(cap.glob('logits-*.f32'))
            if not files:
                fails.append(f'MISSING INPUT: no captures in {cap}')
            k = 0
            for f in files:
                n += 1
                g = run / f.name
                if not g.is_file():
                    fails.append(f'missing output {g}')
                elif g.read_bytes() == f.read_bytes():
                    same += 1
                    k += 1
                else:
                    fails.append(f'differs from the frozen capture: {g}')
            lines.append(f'{mode} {d}: {k} of {len(files)} logits files byte-identical to {cap.name}')
    if n != EXPECT_CAPTURES:
        fails.append(f'{n} capture files, not {EXPECT_CAPTURES}')
    lines.append(f'metrics {arm}: {same} of {n} byte-identical; JVM options {want_opts!r} (+ fast exact)')
    return fails, lines


def bits(out, arm, flags):
    fails, lines = bits_checks(out, arm, flags)
    return verdict(f'BITS-{arm.upper()}', fails, lines)


def tests_checks(reports, cls):
    p = Path(reports)
    if not p.is_dir():
        return [f'reports directory missing: {p}'], []
    files = sorted(p.glob(f'TEST-*.{cls}.xml'))
    if len(files) != 1:
        return [f'{len(files)} reports for {cls} in {p}'], []
    try:
        r = ET.parse(files[0]).getroot()
        n = {k: int(r.get(k)) for k in ('tests', 'failures', 'errors', 'skipped')}
    except Exception as e:  # unparsable: a failure, never a pass
        return [f'unparsable report {files[0]}: {e!r}'], []
    line = f"{cls}: tests {n['tests']}, failures {n['failures']}, errors {n['errors']}, skipped {n['skipped']}"
    fails = [line] if n['tests'] <= 0 or n['failures'] or n['errors'] or n['skipped'] else []
    return fails, [line]


def tests(reports, cls):
    fails, lines = tests_checks(reports, cls)
    return verdict('TESTS', fails, lines)


def receipts_checks(d, manifest):
    d = Path(d)
    fails, lines = [], []
    if not re.fullmatch(r'[0-9a-f]{64}', manifest or ''):
        fails.append(f'expected manifest {manifest!r} is not a SHA-256')
    for mode, tag in (('DEFAULT', 'default'), ('FAST_EXACT', 'fast_exact')):
        f = d / f'receipt-{tag}.txt'
        if not f.is_file():
            fails.append(f'missing receipt {f}')
            continue
        kv = dict(l.split('=', 1) for l in f.read_text().splitlines() if '=' in l)
        for key, want in (('kernels.shaderManifest', manifest), ('model.sha256', MODEL_SHA256), ('numeric.mode', mode),
                          ('contract', 'v2'), ('chatTemplate.sha256', 'null')):
            if kv.get(key) != want:
                fails.append(f'{f.name}: {key}={kv.get(key)!r}, not {want!r}')
        for key in ('engine.version', 'kernels.version', 'gpu.runtime.version', 'execution.device', 'execution.osBuild'):
            if not kv.get(key) or kv.get(key) == 'unknown':
                fails.append(f'{f.name}: {key}={kv.get(key)!r}')
        lines.append(f'{f.name}: engine {kv.get("engine.version")}, DynamisMLKernels {kv.get("kernels.version")} '
                     f'(manifest {kv.get("kernels.shaderManifest")}), DynamisGPU {kv.get("gpu.runtime.version")}, '
                     f'OS build {kv.get("execution.osBuild")}')
    return fails, lines


def receipts(d, manifest):
    fails, lines = receipts_checks(d, manifest)
    return verdict('RECEIPTS', fails, lines)


def median_low(values):
    s = sorted(values)
    return s[(len(s) + 1) // 2 - 1]


def overhead_checks(d):
    d = Path(d)
    fails, lines = [], []
    props_file, runs_file = d / 'overhead.properties', d / 'runs.csv'
    if not props_file.is_file() or not runs_file.is_file():
        return [f'missing {props_file} or {runs_file}'], lines
    props = dict(l.split('=', 1) for l in props_file.read_text().splitlines() if '=' in l)
    try:
        stated = float(props['overhead_fraction'])
        pairs = int(props['pairs'])
        limit = float(props['limit'])
    except (KeyError, ValueError) as e:
        return [f'unparsed overhead.properties: {e!r}'], lines
    if limit != LIMIT:
        fails.append(f'limit {limit}, not {LIMIT}')
    with runs_file.open() as f:
        rows = list(csv.DictReader(f))
    by_pair = {}
    tokens = set()
    for r in rows:
        try:
            p, arm, med, steps = int(r['pair']), r['arm'], int(r['median_gap_ns']), int(r['steps'])
            tokens.add(int(r['tokens']))
        except (KeyError, ValueError) as e:
            return [f'unparsed runs.csv row {r}: {e!r}'], lines
        if steps < MIN_STEPS:
            fails.append(f'pair {p} {arm}: {steps} steps, fewer than {MIN_STEPS}')
        if arm not in ('on', 'off') or (p, arm) in by_pair:
            fails.append(f'bad or duplicate row: pair {p} arm {arm!r}')
        by_pair[(p, arm)] = med
    if len(rows) != 2 * pairs or any((p, a) not in by_pair for p in range(pairs) for a in ('on', 'off')):
        fails.append(f'{len(rows)} runs for {pairs} pairs: not one on and one off per pair')
        return fails, lines
    if len(tokens) != 1:
        fails.append(f'runs drew different numbers of tokens: {sorted(tokens)}')
    ratios = [by_pair[(p, 'on')] / by_pair[(p, 'off')] for p in range(pairs)]
    recomputed = statistics.median(ratios) - 1
    if abs(recomputed - stated) > 1e-5:
        fails.append(f'overhead {stated} in the file, {recomputed:.6f} recomputed from runs.csv')
    if not recomputed < LIMIT:
        fails.append(f'overhead {recomputed * 100:.3f}% of a 4K step, not below {LIMIT * 100:.1f}%')
    if props.get('verdict') != ('PASS' if recomputed < LIMIT else 'FAIL'):
        fails.append(f'the test\'s verdict {props.get("verdict")!r} disagrees')
    lines.append(f'overhead {recomputed * 100:+.3f}% of a 4K step (median of {pairs} paired on/off ratios; p10-p90 '
                 f'{props.get("ratio_p10")}-{props.get("ratio_p90")}); pooled {float(props.get("pooled_overhead_fraction", "nan")) * 100:+.3f}%; '
                 f'recorder {props.get("recorder_ns_per_step")} ns/step; off step median {props.get("pooled_median_off_ns")} ns; '
                 f'limit {LIMIT * 100:.1f}%')
    return fails, lines


def overhead(d):
    fails, lines = overhead_checks(d)
    return verdict('OVERHEAD', fails, lines)


def final(out, parts, flags, manifest, m2):
    out = Path(out)
    fails, lines = [], []
    status = out / 'status.txt'
    recorded = {}
    if status.is_file():
        for l in status.read_text().splitlines():
            m = re.fullmatch(r'(\S+) (\S+) exit (-?\d+)', l.strip())
            if m:
                recorded[(m.group(1), m.group(2))] = int(m.group(3))
    for part in parts:
        steps = {k: v for k, v in recorded.items() if k[0] == part}
        if not steps:
            fails.append(f'{part}: no recorded exit codes in {status}')
        for (p, step), rc in sorted(steps.items()):
            if rc != 0:
                fails.append(f'{part} {step}: exit {rc}')
        if part == 'build':
            cp = Path(out / 'runtime-cp.txt')
            if not cp.is_file():
                fails.append('build: no runtime class path copy')
            else:
                jars = cp.read_text().strip().split(':')
                dmk = [j for j in jars if 'dynamis-ml-kernels' in j]
                if len(dmk) != 2 or any(not j.startswith(m2.rstrip('/') + '/') for j in dmk):
                    fails.append(f'build: DynamisMLKernels not both from {m2}: {dmk}')
            man = out / 'manifest.log'
            if not man.is_file() or 'shader resources identical to the expected manifest' not in man.read_text():
                fails.append('build: the kernel jar\'s shader manifest was not confirmed')
            lines.append('build: recorded')
        elif part in ('bits-on', 'bits-off'):
            f, l = bits_checks(out / part, part.split('-')[1], flags)
            fails += [f'{part}: {x}' for x in f]
            lines += [f'{part}: {x}' for x in l]
        elif part == 'bits-test':
            f, l = tests_checks(out / 'bits-test-reports', 'MetricsBitsHardwareTest')
            fails += [f'{part}: {x}' for x in f]
            lines += [f'{part}: {x}' for x in l]
            f, l = receipts_checks(out / 'bits-test-out', manifest)
            fails += [f'{part}: {x}' for x in f]
            lines += [f'{part}: {x}' for x in l]
        elif part == 'overhead':
            f, l = tests_checks(out / 'overhead-reports', 'MetricsOverheadHardwareTest')
            fails += [f'{part}: {x}' for x in f]
            lines += [f'{part}: {x}' for x in l]
            f, l = overhead_checks(out / 'overhead')
            fails += [f'{part}: {x}' for x in f]
            lines += [f'{part}: {x}' for x in l]
        else:
            fails.append(f'unknown part {part}')
    return verdict('OBSERVABILITY GPU CHECKS', fails, lines)


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return verdict('JUDGE', ['no subcommand'])
    cmd, args = argv[1], argv[2:]
    if cmd == 'classpath' and len(args) == 2:
        return classpath(*args)
    if cmd == 'bits' and len(args) == 3:
        return bits(*args)
    if cmd == 'tests' and len(args) == 2:
        return tests(*args)
    if cmd == 'receipts' and len(args) == 2:
        return receipts(*args)
    if cmd == 'overhead' and len(args) == 1:
        return overhead(*args)
    if cmd == 'final' and len(args) >= 5:
        out, flags, manifest, m2, *parts = args
        return final(out, parts, flags, manifest, m2)
    return verdict('JUDGE', [f'bad arguments: {argv[1:]}'])


if __name__ == '__main__':
    try:
        sys.exit(main(sys.argv))
    except SystemExit:
        raise
    except Exception as e:  # anything unexpected fails closed
        print(f'failed: obs-judge.py error: {e!r}')
        print('JUDGE FAIL: 1')
        sys.exit(1)
