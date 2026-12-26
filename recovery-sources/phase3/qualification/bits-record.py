"""Phase 3 qualification gate precondition: the bits-gate PASS record of one frozen arm (the maintainer's approved item 6,
2026-12-14 17:25: the qualification build is frozen as an arm, and its four frozen captures pass before the first timed
run).

bits-gate-flags.sh (phase3/) gates an engine WORKTREE built on a pinned DynamisMLKernels repository and writes OUT/:
queue.log (engine short commit and uncommitted paths, DMK short commit, the shader-manifest check's exit, the build's
exit and JVM flags, then per mode and depth "checkpoint exit N; vs CAPTURE: identical I, different D", then "bits gate:
PASS|FAIL"), manifest.log (shader_manifest.py's output), and OUT/{default,fast-exact}-{4k,32k}/logits-*.f32. setup-arm.sh
freezes an arm separately (arm.json: engine commit, engine jar and runtime jar SHA-256s, shader manifest). Nothing ties a
gate run to an arm, so this record does.

`write ARM GATE_OUT ENGINE_WORKTREE` derives the record and refuses (exit 1, nothing written) unless every check holds:
  - queue.log parses completely: 0 uncommitted paths, manifest exit 0, build exit 0, the four checkpoint lines with exit
    0 and different 0, and "bits gate: PASS";
  - the comparisons are RECOMPUTED here: every logits-*.f32 of the four frozen captures (4k-engine-v2 9, 32k-engine-v2 5,
    and the two fast-exact captures; 28 files) is byte-identical to the gate's output, 28 of 28, matching the log;
  - manifest.log's manifest equals arm.json's shader_manifest;
  - the gate's engine short commit and DMK short commit prefix arm.json's engine_commit and dmk_commit, and the worktree
    is still at that commit with no changes;
  - the jars the gate ran are the arm's: the worktree's engine jar SHA-256 equals arm.json's engine_jar_sha256 (and the
    arm's jar on disk), and every jar in the worktree's target/runtime-cp.txt (the gate's build classpath) has the
    SHA-256 arm.json records for that name (so DynamisMLKernels' Java code is pinned too, not only its shaders).
The record (ARM/bits-gate.json unless --out) carries the arm's identity (arm.json's SHA-256, engine jar, runtime jars,
manifest), the gate's JVM flags (the qualification runs the arm with exactly these), the four captures' counts, and the
gate directory.

`check ARM [--record FILE]` (campaign.py calls check() before any run) re-verifies: the record's format and PASS, arm.json
unchanged since (SHA-256), the engine jar on disk, the manifest, 4 captures with exit 0 and 0 different, identical 28 of
28, and recomputes the 28 comparisons from the gate directory (still present, queue.log unchanged).

usage: bits-record.py write ARM GATE_OUT ENGINE_WORKTREE [--out FILE]
       bits-record.py check ARM [--record FILE]
(ARM: a name under scratch/w7-3-arms or a path.) Test hook: QUALIFY_FIXTURES replaces ~/actions-runner/fixtures/expresso.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

W = Path(__file__).resolve().parent.parent.parent
ARMS_DIR = W / 'scratch/w7-3-arms'
FIX = Path(os.environ.get('QUALIFY_FIXTURES', str(Path.home() / 'actions-runner/fixtures/expresso')))
FORMAT = 'phase3-bits-gate-record/1'
CAPTURES = [('default', '4k', '4k-engine-v2'), ('default', '32k', '32k-engine-v2'),
            ('fast-exact', '4k', '4k-engine-v2-fast-exact'), ('fast-exact', '32k', '32k-engine-v2-fast-exact')]
EXPECTED_FILES = 28   # 9 + 5 + 9 + 5 logits files in the four frozen captures


class Refused(Exception):
    pass


def sha256(p):
    with open(p, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def arm_dir(arm):
    p = Path(arm)
    return p if ('/' in arm and p.is_dir()) else ARMS_DIR / arm


def compare(gate, mode, d, cap):
    """(identical, files) recomputed for one capture; a missing gate file is a refusal, not a difference."""
    capdir = FIX / cap
    files = sorted(capdir.glob('logits-*.f32'))
    if not files:
        raise Refused(f'MISSING INPUT: no logits in {capdir}')
    same = 0
    for f in files:
        g = gate / f'{mode}-{d}' / f.name
        if not g.is_file():
            raise Refused(f'MISSING INPUT: {g}')
        same += f.read_bytes() == g.read_bytes()
    return same, len(files)


def parse_queue(text):
    q = {}
    m = re.findall(r'engine (\w+) \((\d+) uncommitted paths\); DMK (\w+)', text)
    if len(m) != 1:
        raise Refused(f'queue.log: {len(m)} engine lines')
    q['engine_short'], q['uncommitted'], q['dmk_short'] = m[0][0], int(m[0][1]), m[0][2]
    m = re.findall(r'pinned kernel jar shader manifest: exit (\d+)', text)
    if m != ['0']:
        raise Refused(f'queue.log: shader manifest check {m}')
    m = re.findall(r'engine build: exit (\d+)(?:; JVM flags: (.*))?$', text, re.M)
    if len(m) != 1 or m[0][0] != '0':
        raise Refused(f'queue.log: engine build {m}')
    flags = m[0][1].strip()
    q['jvm_flags'] = [] if flags in ('', 'none') else flags.split()
    caps = {}
    for mode, d, rc, cap, same, diff in re.findall(r'(default|fast-exact) (4k|32k): checkpoint exit (\d+); vs (\S+): identical (\d+), '
                                                   r'different (\d+)', text):
        if (mode, d) in caps:
            raise Refused(f'queue.log: {mode} {d} twice')
        caps[(mode, d)] = dict(mode=mode, depth=d, capture=cap, checkpoint_exit=int(rc), identical=int(same), different=int(diff))
    q['captures'] = caps
    m = re.findall(r'bits gate: (PASS|FAIL)', text)
    q['verdict'] = m[-1] if len(m) == 1 else None
    return q


def write(arm, gate, worktree, out=None):
    a = arm_dir(arm)
    gate, worktree = Path(gate).resolve(), Path(worktree).resolve()
    aj = a / 'arm.json'
    for f in (aj, gate / 'queue.log', gate / 'manifest.log'):
        if not f.is_file():
            raise Refused(f'MISSING INPUT: {f}')
    info = json.loads(aj.read_text())
    q = parse_queue((gate / 'queue.log').read_text())
    if q['verdict'] != 'PASS':
        raise Refused(f'the gate did not pass: {q["verdict"]}')
    if q['uncommitted'] != 0:
        raise Refused(f'the gate ran a worktree with {q["uncommitted"]} uncommitted paths')
    caps = []
    total_same = total_files = 0
    for mode, d, cap in CAPTURES:
        c = q['captures'].get((mode, d))
        if c is None:
            raise Refused(f'queue.log: no {mode} {d} line')
        if c['capture'] != cap or c['checkpoint_exit'] != 0 or c['different'] != 0:
            raise Refused(f'{mode} {d}: {c}')
        same, files = compare(gate, mode, d, cap)
        if same != files or same != c['identical']:
            raise Refused(f'{mode} {d}: recomputed {same} of {files} identical, the log says {c["identical"]}')
        c['files'] = files
        caps.append(c)
        total_same += same
        total_files += files
    if total_same != EXPECTED_FILES or total_files != EXPECTED_FILES:
        raise Refused(f'{total_same} of {total_files} identical; the four captures hold {EXPECTED_FILES}')
    mm = re.search(r'shader manifest ([0-9a-f]{64})', (gate / 'manifest.log').read_text())
    if not mm or 'identical to the expected manifest' not in (gate / 'manifest.log').read_text():
        raise Refused('manifest.log: no verified manifest')
    if mm.group(1) != info.get('shader_manifest'):
        raise Refused(f'gate manifest {mm.group(1)[:12]} is not the arm\'s {str(info.get("shader_manifest"))[:12]}')
    if not info.get('engine_commit', '').startswith(q['engine_short']) or not info.get('dmk_commit', '').startswith(q['dmk_short']):
        raise Refused(f'gate engine {q["engine_short"]} / DMK {q["dmk_short"]} are not the arm\'s '
                      f'{info.get("engine_commit", "")[:9]} / {info.get("dmk_commit", "")[:9]}')
    head = subprocess.run(['git', '-C', str(worktree), 'rev-parse', 'HEAD'], capture_output=True, text=True)
    st = subprocess.run(['git', '-C', str(worktree), 'status', '--porcelain'], capture_output=True, text=True)
    if head.returncode != 0 or st.returncode != 0:
        raise Refused(f'git on {worktree} failed (exit {head.returncode} / {st.returncode})')
    if not head.stdout.strip().startswith(q['engine_short']) or st.stdout.strip():
        raise Refused(f'the worktree moved since the gate: {head.stdout.strip()[:9]}, {len(st.stdout.splitlines())} changed paths')
    jars = [j for j in (worktree / 'target').glob('expresso-inference-*.jar') if not re.search(r'sources|javadoc', j.name)]
    if len(jars) != 1:
        raise Refused(f'{len(jars)} engine jars in {worktree / "target"}')
    if sha256(jars[0]) != info.get('engine_jar_sha256') or sha256(info['engine_jar']) != info.get('engine_jar_sha256'):
        raise Refused('the gate\'s engine jar is not the arm\'s (SHA-256)')
    cpf = worktree / 'target/runtime-cp.txt'
    if not cpf.is_file():
        raise Refused(f'MISSING INPUT: {cpf}')
    runtime = {}
    for p in cpf.read_text().strip().split(':'):
        runtime[Path(p).name] = sha256(p)
    if runtime != info.get('runtime'):
        diff = sorted(k for k in set(runtime) | set(info.get('runtime', {})) if runtime.get(k) != info.get('runtime', {}).get(k))
        raise Refused(f'the gate\'s runtime jars are not the arm\'s: {diff}')
    rec = dict(format=FORMAT, verdict='PASS', arm=a.name, arm_dir=str(a), arm_json_sha256=sha256(aj),
               engine_commit=info['engine_commit'], dmk_commit=info['dmk_commit'], engine_jar_sha256=info['engine_jar_sha256'],
               runtime_sha256=info['runtime'], shader_manifest=info['shader_manifest'], jvm_flags=q['jvm_flags'],
               gate=dict(dir=str(gate), queue_log_sha256=sha256(gate / 'queue.log'), engine_short=q['engine_short'],
                         dmk_short=q['dmk_short'], worktree=str(worktree)),
               captures=caps, identical=total_same, files=total_files, fixtures=str(FIX),
               written=time.strftime('%Y-%m-%dT%H:%M:%S%z'), writer='phase3/qualification/bits-record.py')
    dest = Path(out) if out else a / 'bits-gate.json'
    dest.write_text(json.dumps(rec, indent=1) + '\n')
    return dest, rec


def check(arm, record=None):
    """The gate precondition: returns the record (its jvm_flags are the arm's qualification flags); raises Refused."""
    a = arm_dir(arm)
    rf = Path(record) if record else a / 'bits-gate.json'
    if not rf.is_file():
        raise Refused(f'no bits-gate PASS record for {a.name}: {rf} is missing (bits-record.py write ...)')
    try:
        rec = json.loads(rf.read_text())
    except ValueError as e:
        raise Refused(f'{rf}: not JSON ({e})')
    if rec.get('format') != FORMAT or rec.get('verdict') != 'PASS':
        raise Refused(f'{rf}: format {rec.get("format")!r}, verdict {rec.get("verdict")!r}')
    aj = a / 'arm.json'
    if not aj.is_file():
        raise Refused(f'MISSING INPUT: {aj}')
    info = json.loads(aj.read_text())
    if rec.get('arm_json_sha256') != sha256(aj):
        raise Refused(f'{aj} changed since the record (or the record is another arm\'s)')
    if rec.get('engine_jar_sha256') != info.get('engine_jar_sha256') or sha256(info['engine_jar']) != rec.get('engine_jar_sha256'):
        raise Refused('the engine jar is not the gated one (SHA-256)')
    if rec.get('runtime_sha256') != info.get('runtime') or rec.get('shader_manifest') != info.get('shader_manifest'):
        raise Refused('the runtime jars or shader manifest differ from the gated ones')
    if not isinstance(rec.get('jvm_flags'), list):
        raise Refused('the record has no JVM flag list')
    caps = rec.get('captures') or []
    if sorted((c.get('mode'), c.get('depth'), c.get('capture')) for c in caps) != sorted(CAPTURES):
        raise Refused(f'the record has captures {[(c.get("mode"), c.get("depth")) for c in caps]}, not the four')
    for c in caps:
        if c.get('checkpoint_exit') != 0 or c.get('different') != 0 or c.get('identical') != c.get('files') or not c.get('files'):
            raise Refused(f'capture {c.get("mode")} {c.get("depth")}: {c}')
    if rec.get('identical') != EXPECTED_FILES or rec.get('files') != EXPECTED_FILES:
        raise Refused(f'identical {rec.get("identical")} of {rec.get("files")}, not {EXPECTED_FILES} of {EXPECTED_FILES}')
    gate = Path(rec.get('gate', {}).get('dir', ''))
    if not (gate / 'queue.log').is_file() or sha256(gate / 'queue.log') != rec['gate'].get('queue_log_sha256'):
        raise Refused(f'the gate directory {gate} is gone or its queue.log changed')
    same = files = 0
    for mode, d, cap in CAPTURES:
        s, n = compare(gate, mode, d, cap)
        same, files = same + s, files + n
    if same != EXPECTED_FILES or files != EXPECTED_FILES:
        raise Refused(f'recomputed: {same} of {files} identical')
    return rec


def main():
    args = sys.argv[1:]
    out = record = None
    if '--out' in args:
        i = args.index('--out'); out = args[i + 1]; del args[i:i + 2]
    if '--record' in args:
        i = args.index('--record'); record = args[i + 1]; del args[i:i + 2]
    try:
        if len(args) == 4 and args[0] == 'write':
            dest, rec = write(args[1], args[2], args[3], out)
            print(f'bits-gate record written: {dest} (PASS, {rec["identical"]} of {rec["files"]} identical; JVM flags: '
                  f'{" ".join(rec["jvm_flags"]) or "none"})')
        elif len(args) == 2 and args[0] == 'check':
            rec = check(args[1], record)
            print(f'bits-gate record OK: {rec["arm"]}, {rec["identical"]} of {rec["files"]} identical, engine jar '
                  f'{rec["engine_jar_sha256"][:12]}, manifest {rec["shader_manifest"][:12]}, JVM flags: {" ".join(rec["jvm_flags"]) or "none"}')
        else:
            sys.exit(__doc__)
    except Refused as e:
        print(f'REFUSED: {e}', file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
