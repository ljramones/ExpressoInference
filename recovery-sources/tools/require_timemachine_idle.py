"""Pre-window check (the maintainer, 2026-12-15 14:00, decision 3; changed 2026-12-15 18:00, decision 5): Time Machine
is off and idle before a timing window. Time Machine started twice inside the 12:30 window (no effect on those runs). The
maintainer switches automatic backups off and backs up manually outside windows, so this check enforces that.
Fails closed (exit 1): automatic backups are on, their setting can't be read, a backup is running, or `tmutil status`
fails or can't be parsed. Passes (exit 0) only when automatic backups are off and no backup runs now.
Prints one line, "TIME MACHINE: ...", for the window log. Test hooks (fail-closed suite only): TIMEMACHINE_TMUTIL and
TIMEMACHINE_DEFAULTS replace /usr/bin/tmutil and /usr/bin/defaults."""
import os
import re
import subprocess
import sys

TMUTIL = os.environ.get('TIMEMACHINE_TMUTIL', '/usr/bin/tmutil')
DEFAULTS = os.environ.get('TIMEMACHINE_DEFAULTS', '/usr/bin/defaults')

try:
    p = subprocess.run([TMUTIL, 'status'], capture_output=True, text=True, timeout=30)
except Exception as e:  # noqa: BLE001
    print(f'TIME MACHINE FAIL: tmutil status did not run ({type(e).__name__})'); sys.exit(1)
m = re.search(r'^\s*Running\s*=\s*(\d+)\s*;', p.stdout, re.M)
if p.returncode != 0 or not m:
    print(f'TIME MACHINE FAIL: tmutil status exit {p.returncode}, Running field {"found" if m else "missing"}'); sys.exit(1)
running = m.group(1) != '0'
phase = re.search(r'^\s*BackupPhase\s*=\s*(\w+)\s*;', p.stdout, re.M)
try:
    a = subprocess.run([DEFAULTS, 'read', '/Library/Preferences/com.apple.TimeMachine', 'AutoBackup'],
                       capture_output=True, text=True, timeout=30)
    auto = {'0': 'off', '1': 'on'}.get(a.stdout.strip(), 'unknown') if a.returncode == 0 else 'unknown'
except Exception:  # noqa: BLE001
    auto = 'unknown'
if running:
    print(f'TIME MACHINE FAIL: a backup is running (phase {phase.group(1) if phase else "?"}; automatic backups {auto})'); sys.exit(1)
if auto != 'off':
    print(f'TIME MACHINE FAIL: automatic backups {auto} (they must be off: a scheduled backup can start inside the window)')
    sys.exit(1)
print('TIME MACHINE: automatic backups off; no backup running'); sys.exit(0)
