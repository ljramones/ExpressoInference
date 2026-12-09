#!/usr/bin/env python3
"""Copy a bench/run.py output directory into the repository as a publishable record.

    python3 bench/publish.py OUTPUT bench/results/<date>-<machine>/campaign

The copy drops logit dumps (*.f32) and compiled example classes, gzips text files larger than 200 KB, and writes the
user's home directory as ~ in every text file (.github/scripts/check-no-home-paths.sh fails CI on a home path).
Measured values are not touched. The destination must not exist yet.
"""
import gzip
from pathlib import Path
import re
import shutil
import sys

SKIP_SUFFIXES = {".f32"}
SKIP_DIRS = {"example-classes"}
GZIP_ABOVE = 200_000


def publish(source, destination, home=None):
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise SystemExit(f"{destination} exists; publish into a new directory")
    home = str(home or Path.home())
    prefix = re.compile(re.escape(home) + r"(?=[/\\\"'\s`)]|$)", re.M)
    files = 0
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        if not path.is_file() or path.suffix in SKIP_SUFFIXES or SKIP_DIRS & set(relative.parts):
            continue
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        data = path.read_bytes()
        try:
            data = prefix.sub("~", data.decode("utf-8")).encode("utf-8")
        except UnicodeDecodeError:
            pass
        if len(data) > GZIP_ABOVE and path.suffix not in {".gz", ".zip"}:
            target = target.with_name(target.name + ".gz")
            with gzip.GzipFile(target, "wb", mtime=0) as stream:
                stream.write(data)
        else:
            target.write_bytes(data)
        files += 1
    return files


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    print(f"{publish(sys.argv[1], sys.argv[2])} files published to {sys.argv[2]}")
