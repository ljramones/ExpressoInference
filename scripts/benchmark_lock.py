"""Serialize GPU measurements on one host, including runs from NNJava."""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path

# Both repositories use this inode, even when their runners have different TMPDIRs.
LOCK_PATH = Path("/tmp/dynamis-gpu-benchmark.lock")
INHERITED_FD = "DYNAMISGPU_BENCHMARK_LOCK_FD"


@contextmanager
def benchmark_lock():
    try:
        inherited = int(os.environ.get(INHERITED_FD, "-1"))
        same_lock = os.path.samestat(os.fstat(inherited), LOCK_PATH.stat())
    except (OSError, ValueError):
        same_lock = False
    if same_lock:
        fcntl.flock(inherited, fcntl.LOCK_EX)
        yield inherited
        return

    # A read-only descriptor supports flock. Separate runner accounts only need read access.
    while True:
        try:
            fd = os.open(LOCK_PATH, os.O_RDONLY | os.O_CREAT | os.O_EXCL, 0o444)
            os.fchmod(fd, 0o444)
        except FileExistsError:
            fd = os.open(LOCK_PATH, os.O_RDONLY | os.O_NOFOLLOW)
        lock = os.fdopen(fd, "rb")
        fcntl.flock(fd, fcntl.LOCK_EX)
        # The path must still name the inode just locked. If the file was removed or replaced while this process
        # waited, a newcomer may hold the new file's lock at the same time: retry on the current file.
        try:
            if os.path.samestat(os.fstat(fd), os.stat(LOCK_PATH, follow_symlinks=False)):
                break
        except FileNotFoundError:
            pass
        lock.close()
    with lock:
        yield lock.fileno()
