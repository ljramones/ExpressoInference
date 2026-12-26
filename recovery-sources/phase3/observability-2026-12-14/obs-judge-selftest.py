"""Self-test of obs-judge.py on synthetic outputs (CPU only, no GPU): each check passes on good files and fails closed on
a missing file, a changed byte, a wrong JVM option, a failed test, a wrong manifest or an overhead at the limit.
Usage: python3 -I obs-judge-selftest.py   (last line "SELFTEST PASS" or "SELFTEST FAIL: n")"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
JUDGE = HERE / 'obs-judge.py'
FIX = Path.home() / 'actions-runner/fixtures/expresso'
MANIFEST = 'a' * 64
fails = []


def judge(*args):
    r = subprocess.run([sys.executable, '-I', str(JUDGE), *map(str, args)], capture_output=True, text=True)
    return r.returncode, r.stdout


def expect(name, rc_want, *args):
    rc, out = judge(*args)
    ok = (rc == 0) == (rc_want == 0)
    print(f'{"ok  " if ok else "FAIL"} {name}: exit {rc} ({out.strip().splitlines()[-1] if out.strip() else "no output"})')
    if not ok:
        fails.append(name)


def bits_dir(root, arm, flags=''):
    d = root / f'bits-{arm}'
    for mode in ('default', 'fast-exact'):
        for depth in ('4k', '32k'):
            run = d / f'{mode}-{depth}'
            run.mkdir(parents=True)
            cap = FIX / f'{depth}-engine-v2{"-fast-exact" if mode == "fast-exact" else ""}'
            for f in cap.glob('logits-*.f32'):
                shutil.copyfile(f, run / f.name)
            opts = f'-Dexpresso.metrics={"true" if arm == "on" else "false"}' + (f' {flags}' if flags else '')
            if mode == 'fast-exact':
                opts = '-Dexpresso.numeric=fast-exact ' + opts
            (run / 'process.log').write_text(f'Picked up JAVA_TOOL_OPTIONS: {opts}\nother\n')
            (d / f'{mode}-{depth}.rc').write_text('0\n')
    return d


def report(d, cls, tests=3, failures=0, skipped=0):
    d.mkdir(parents=True, exist_ok=True)
    (d / f'TEST-org.dynamisengine.nn.inference.llama31metal.{cls}.xml').write_text(
        f'<testsuite name="org.dynamisengine.nn.inference.llama31metal.{cls}" tests="{tests}" failures="{failures}" '
        f'errors="0" skipped="{skipped}"></testsuite>')


def receipts(d, manifest=MANIFEST):
    d.mkdir(parents=True, exist_ok=True)
    for mode, tag in (('DEFAULT', 'default'), ('FAST_EXACT', 'fast_exact')):
        (d / f'receipt-{tag}.txt').write_text(
            f'chatTemplate.sha256=null\ncontract=v2\nengine.version=0.2.0\nexecution.device=Apple M4 Max\nexecution.osBuild=26A1\n'
            f'gpu.runtime.version=2.1.0\nkernels.shaderManifest={manifest}\nkernels.version=0.2.1\n'
            f'model.sha256=667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29\nnumeric.mode={mode}\n')


def overhead(d, on_ns=12_500_000, off_ns=12_480_000, pairs=4, verdict=None):
    d.mkdir(parents=True, exist_ok=True)
    rows = ['pair,slot,arm,tokens,steps,median_gap_ns,mean_gap_ns,ttft_ns']
    for p in range(pairs):
        rows.append(f'{p},0,off,128,127,{off_ns},{off_ns}.0,5')
        rows.append(f'{p},1,on,128,127,{on_ns},{on_ns}.0,5')
    (d / 'runs.csv').write_text('\n'.join(rows) + '\n')
    frac = on_ns / off_ns - 1
    v = verdict or ('PASS' if frac < 0.005 else 'FAIL')
    (d / 'overhead.properties').write_text(f'pairs={pairs}\noverhead_fraction={frac:.6f}\nlimit=0.0050\nverdict={v}\n'
                                          f'pooled_overhead_fraction={frac:.6f}\nratio_p10=1\nratio_p90=1\n')


with tempfile.TemporaryDirectory() as t:
    root = Path(t)
    d = bits_dir(root, 'on')
    expect('bits on, identical', 0, 'bits', d, 'on', '')
    expect('bits on judged as off', 1, 'bits', d, 'off', '')
    expect('bits on with flags not used', 1, 'bits', d, 'on', '-Dexpresso.foldRopeKv=true')
    f = next((d / 'default-4k').glob('logits-*.f32'))
    b = bytearray(f.read_bytes()); b[100] ^= 1; f.write_bytes(bytes(b))
    expect('bits: one changed byte', 1, 'bits', d, 'on', '')
    shutil.rmtree(d)
    d = bits_dir(root, 'on', '-Dexpresso.foldRopeKv=true')
    expect('bits on with the arm flags', 0, 'bits', d, 'on', '-Dexpresso.foldRopeKv=true')
    next((d / 'fast-exact-32k').glob('logits-*.f32')).unlink()
    expect('bits: a missing file', 1, 'bits', d, 'on', '-Dexpresso.foldRopeKv=true')
    shutil.rmtree(d)
    d = bits_dir(root, 'off')
    (d / 'default-32k.rc').write_text('1\n')
    expect('bits: a checkpoint exit 1', 1, 'bits', d, 'off', '')
    expect('bits: no directory', 1, 'bits', root / 'absent', 'off', '')

    report(root / 'r1', 'MetricsBitsHardwareTest')
    expect('tests pass', 0, 'tests', root / 'r1', 'MetricsBitsHardwareTest')
    report(root / 'r2', 'MetricsBitsHardwareTest', failures=1)
    expect('tests: a failure', 1, 'tests', root / 'r2', 'MetricsBitsHardwareTest')
    report(root / 'r3', 'MetricsBitsHardwareTest', skipped=3)
    expect('tests: skipped (no model property)', 1, 'tests', root / 'r3', 'MetricsBitsHardwareTest')
    expect('tests: no report', 1, 'tests', root / 'r1', 'MetricsOverheadHardwareTest')
    (root / 'r4').mkdir()
    (root / 'r4' / 'TEST-x.MetricsBitsHardwareTest.xml').write_text('<testsuite')
    expect('tests: unparsable report', 1, 'tests', root / 'r4', 'MetricsBitsHardwareTest')

    receipts(root / 'rc1')
    expect('receipts pass', 0, 'receipts', root / 'rc1', MANIFEST)
    expect('receipts: another manifest', 1, 'receipts', root / 'rc1', 'b' * 64)
    (root / 'rc1' / 'receipt-fast_exact.txt').unlink()
    expect('receipts: one missing', 1, 'receipts', root / 'rc1', MANIFEST)

    overhead(root / 'o1')
    expect('overhead 0.16%', 0, 'overhead', root / 'o1')
    overhead(root / 'o2', on_ns=12_542_500, off_ns=12_480_000)
    expect('overhead just above 0.5%', 1, 'overhead', root / 'o2')
    overhead(root / 'o3', verdict='PASS', on_ns=12_700_000)
    expect('overhead: the test claims PASS at 1.8%', 1, 'overhead', root / 'o3')
    overhead(root / 'o4')
    (root / 'o4' / 'runs.csv').write_text((root / 'o4' / 'runs.csv').read_text().replace('127', '12', 1))
    expect('overhead: a short run', 1, 'overhead', root / 'o4')
    expect('overhead: no directory', 1, 'overhead', root / 'absent')

    out = root / 'final'
    out.mkdir()
    shutil.copytree(bits_dir(root / 'f', 'on'), out / 'bits-on')
    report(out / 'overhead-reports', 'MetricsOverheadHardwareTest')
    overhead(out / 'overhead')
    (out / 'status.txt').write_text('bits-on default-4k exit 0\nbits-on judge exit 0\noverhead mvn exit 0\noverhead report exit 0\n'
                                    'overhead judge exit 0\n')
    expect('final pass', 0, 'final', out, '', MANIFEST, '/m2', 'bits-on', 'overhead')
    expect('final: a part never ran', 1, 'final', out, '', MANIFEST, '/m2', 'bits-on', 'overhead', 'bits-test')
    (out / 'status.txt').write_text((out / 'status.txt').read_text().replace('overhead mvn exit 0', 'overhead mvn exit 1'))
    expect('final: a recorded exit 1', 1, 'final', out, '', MANIFEST, '/m2', 'bits-on', 'overhead')

print('SELFTEST PASS' if not fails else f'SELFTEST FAIL: {len(fails)} ({", ".join(fails)})')
sys.exit(0 if not fails else 1)
