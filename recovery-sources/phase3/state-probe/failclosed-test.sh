#!/bin/bash
# Fail-closed tests for the slow-state probe's guards (the maintainer's standing rule, 2026-12-14 12:55: any error,
# missing output or unparsed result in a check is a failure, never a pass). No GPU work, no runner service touched
# (STATE_PROBE_RUNNERS=""), a private marker path (STATE_PROBE_MARKER), crafted inputs in a temporary directory.
# Usage: failclosed-test.sh TMPDIR   (needs one finished StateProbe output directory as FIXTURE, default below)
set -u
S=$(cd "$(dirname "$0")" && pwd)
T=${1:?temporary directory}
FIXTURE=${FIXTURE:-}
rm -rf $T; mkdir -p $T/bin
pass=0; fail=0
ok() { echo "PASS: $*"; pass=$((pass + 1)); }
bad() { echo "FAIL: $*"; fail=$((fail + 1)); }

# --- stubs
cat > $T/bin/pgrep-exit2 <<'EOF'
#!/bin/bash
exit 2
EOF
cat > $T/bin/pgrep-listener <<'EOF'
#!/bin/bash
# no workers, no builds, but a runner listener is still alive after the stop
case "$*" in *Listener*) echo 4242; exit 0;; *) exit 1;; esac
EOF
cat > $T/bin/pgrep-race <<EOF
#!/bin/bash
# another window takes the marker while we wait for CI (after our wait for the marker)
case "\$*" in *Worker*) : > $T/marker; exit 1;; *) exit 1;; esac
EOF
chmod +x $T/bin/*

drive() {   # drive NAME PGREP_STUB: runs state-probe.sh with the hooks; prints its exit status
  rm -f $T/marker
  STATE_PROBE_PGREP=$2 STATE_PROBE_RUNNERS="" STATE_PROBE_MARKER=$T/marker bash $S/state-probe.sh $T/$1 7 > $T/$1.out 2>&1
  echo $?
}

# 1. pgrep error during the CI wait stops the window (before any runner service is touched)
rc=$(drive t1 $T/bin/pgrep-exit2)
if [ "$rc" != 0 ] && grep -q "pgrep failed (exit 2) on 'bin/Runner\[.\]Worker': stop" $T/t1/campaign.log && [ ! -e $T/marker ]; then
  ok "1 pgrep exit 2 in the CI wait stops the window (exit $rc), no marker"
else bad "1 pgrep exit 2 (exit $rc)"; cat $T/t1/campaign.log; fi

# 2. a listener left after the runner stop stops the window; the trap removes our marker
rc=$(drive t2 $T/bin/pgrep-listener)
if [ "$rc" != 0 ] && grep -q "runner services did not stop" $T/t2/campaign.log && [ ! -e $T/marker ] && [ ! -e $T/t2/campaign/runs.jsonl ]; then
  ok "2 a runner listener left after the stop stops the window (exit $rc); marker removed by the trap; no run started"
else bad "2 listener left (exit $rc)"; cat $T/t2/campaign.log; fi

# 3. another window takes the marker between our wait and our create: we stop and leave its marker alone
rc=$(drive t3 $T/bin/pgrep-race)
if [ "$rc" != 0 ] && grep -q "another window took the marker first: stop" $T/t3/campaign.log && [ -e $T/marker ]; then
  ok "3 the marker race stops the window (exit $rc) and keeps the other window's marker"
else bad "3 marker race (exit $rc)"; cat $T/t3/campaign.log; fi
rm -f $T/marker

# 4. campaign.py's result parsing: missing or unparsed results are failed runs
python3 - "$S" "$T" <<'EOF'
import importlib.util, json, sys
from pathlib import Path
S, T = Path(sys.argv[1]), Path(sys.argv[2])
spec = importlib.util.spec_from_file_location('campaign', S / 'campaign.py'); c = importlib.util.module_from_spec(spec); spec.loader.exec_module(c)
d = T / 'p4'; d.mkdir()
cases = [
    ('llama: no tg row', dict(kind='llama', depth=4096), '[{"n_prompt": 0, "n_gen": 0, "avg_ts": 1.0}]', 0),
    ('llama: not JSON', dict(kind='llama', depth=4096), 'error: model not found', 0),
    ('llama: wrong depth', dict(kind='llama', depth=4096), '[{"n_gen": 128, "n_depth": 512, "avg_ts": 80.0}]', 0),
    ('llama: exit 1 with a figure', dict(kind='llama', depth=4096), '[{"n_gen": 128, "n_depth": 4096, "avg_ts": 80.0}]', 1),
    ('mlx: result.json missing', dict(kind='mlx', depth=4096, gen=128), '', 0),
    ('ei: cells short, no PROBE_COMPLETE', dict(kind='ei-p', depth=4096, cells=['REF', 'CTRL.p', 'REF']), 'started', 0),
]
(d / 'cells.csv').write_text('header\nrow1\n')
bad = 0
for name, p, out, rc in cases:
    r = c.parse_result(p, d, out, rc)
    good = bool(r.get('failed'))
    print(('PASS' if good else 'FAIL') + f': 4 {name} -> failed={r.get("failed")!r}')
    bad += not good
(d / 'result.json').write_text(json.dumps(dict(generation_tps=90.0, generation_tokens=64, gaps_ms=[11.0])))
r = c.parse_result(dict(kind='mlx', depth=4096, gen=128), d, '', 0)
print(('PASS' if r.get('failed') else 'FAIL') + f': 4 mlx: incomplete result.json -> failed={r.get("failed")!r}'); bad += not r.get('failed')
r = c.parse_result(dict(kind='llama', depth=4096), d, '[{"n_gen": 128, "n_depth": 4096, "avg_ts": 80.0}]', 0)
print(('PASS' if not r.get('failed') and r.get('generation_tok_s') == 80.0 else 'FAIL') + ': 4 llama: a good row passes'); bad += bool(r.get('failed'))
sys.exit(1 if bad else 0)
EOF
[ $? = 0 ] && ok "4 campaign.py result parsing (all cases)" || bad "4 campaign.py result parsing"

# 5. covariates.py: a pgrep error is recorded as an error, never as 0 CI workers
STATE_PROBE_PGREP=$T/bin/pgrep-exit2 python3 $S/covariates.py $T/cov.jsonl x
python3 -c "
import json, sys; c = json.loads(open('$T/cov.jsonl').readline())
sys.exit(0 if c['ci_workers'] == 'error' and any('exit 2' in e for e in c['errors']) else 1)" \
  && ok "5 covariates: pgrep exit 2 -> ci_workers 'error' with the error listed" || { bad "5 covariates"; cat $T/cov.jsonl; }

# 6. summarize.py on crafted runs (needs a finished StateProbe directory as the fixture)
if [ -n "$FIXTURE" ] && [ -f $FIXTURE/cells.csv ]; then
  python3 - "$S" "$T" "$FIXTURE" <<'EOF'
import json, shutil, subprocess, sys
from pathlib import Path
S, T, FIX = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
cells = [l.split(',')[2] for l in (FIX / 'cells.csv').read_text().splitlines()[1:]]
idx = [l.split(',')[0] for l in (FIX / 'cells.csv').read_text().splitlines()[1:]]
good_cov = dict(thermal_state=0, low_power_mode=0, therm='', therm_limits={}, thermal_warning=False, performance_warning=False,
                powermode=2, ac=True, load='3.0 3.0 3.0', ci_workers=0, top=[], errors=[], local='2026-12-14T14:00:00-0500')
base_run = dict(kind='run', engine='ei-p', depth=4096, telemetry=False, validation=False, cells=cells, exit=0, started='2026-12-14T14:00:00-0500',
                seconds=200, power_ok=True, ci_during_run=False, sleep_events=[], probe_complete=True)
variants = {   # name -> (run overrides, covariate overrides for every request, display verdict)
    'good': ({}, {}, 'off'),
    'power_ok None': (dict(power_ok=None), {}, 'off'),
    'CI during run': (dict(ci_during_run=True), {}, 'off'),
    'sleep event': (dict(sleep_events=['2026-12-14 14:01:00 -0500 Sleep']), {}, 'off'),
    'probe_complete False': (dict(probe_complete=False), {}, 'off'),
    'display on': ({}, {}, 'display on'),
    'covariate pgrep error': ({}, dict(ci_workers='error', errors=['/usr/bin/pgrep -f bin/Runner[.]Worker: exit 2']), 'off'),
}
out = T / 's6'; out.mkdir()
runs, md = [], ['| n | kind | arm | depth | start | seconds | display on (s) | verdict |', '|---:|---|---|---:|---|---:|---:|---|']
for n, (name, (ro, co, verdict)) in enumerate(variants.items()):
    d = out / f'{n:03d}-ei-p-4096'
    shutil.copytree(FIX, d)
    with open(d / 'covariates.jsonl', 'w') as f:
        for i in idx:
            f.write(json.dumps(good_cov | co | dict(label=i)) + '\n')
    runs.append(base_run | ro | dict(n=n, dir=d.name, name=name))
    md.append(f'| {n} | run | | 4096 | 14:00:00 | 200 | 0 | {verdict} |')
(out / 'plan.json').write_text(json.dumps(dict(seed=0, smoke=True, estimated_s=0, powermetrics=False, processes=[])))
(out / 'runs.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in runs))
(out / 'display-check.md').write_text('\n'.join(md) + '\n')
bad = 0
# 6a: display-check.exit missing -> MISSING INPUT, exit 2
r = subprocess.run([sys.executable, str(S / 'summarize.py'), str(out)], capture_output=True, text=True)
g = r.returncode == 2 and 'MISSING INPUT' in r.stderr and 'display-check.exit' in r.stderr
print(('PASS' if g else 'FAIL') + f': 6a no display-check.exit -> exit {r.returncode}, {r.stderr.strip()[:80]}'); bad += not g
(out / 'display-check.exit').write_text('1\n')
r = subprocess.run([sys.executable, str(S / 'summarize.py'), str(out)], capture_output=True, text=True)
text = (out / 'summary.md').read_text() if r.returncode == 0 else ''
fails = text.split('## Failures')[1].split('\n## ')[0] if '## Failures' in text else ''
excl = text.split('## Requests excluded')[1].split('\n## ')[0] if '## Requests excluded' in text else ''
for n, name in enumerate(variants):
    if name == 'good':
        g = f'- process {n} ' not in fails
    elif name == 'covariate pgrep error':
        g = f'- process {n} ' not in fails and f'- process {n} cell' in excl and 'CI workers error' in excl
    else:
        g = f'- process {n} ' in fails
    print(('PASS' if g else 'FAIL') + f': 6 {name}: ' + ('kept' if name == 'good' else 'excluded')); bad += not g
# a missing cells.csv in a run that claims success is a hard error
(out / '000-ei-p-4096' / 'covariates.jsonl').unlink(missing_ok=True)
r = subprocess.run([sys.executable, str(S / 'summarize.py'), str(out)], capture_output=True, text=True)
g = r.returncode == 2 and 'MISSING INPUT' in r.stderr
print(('PASS' if g else 'FAIL') + f': 6b a valid run without covariates.jsonl -> exit {r.returncode}, {r.stderr.strip()[:80]}'); bad += not g
sys.exit(1 if bad else 0)
EOF
  [ $? = 0 ] && ok "6 summarize.py exclusions and missing inputs (all cases)" || bad "6 summarize.py"
else
  bad "6 summarize.py: no FIXTURE (a finished StateProbe output directory) given"
fi
echo "fail-closed tests: $pass passed, $fail failed"
[ $fail = 0 ]
