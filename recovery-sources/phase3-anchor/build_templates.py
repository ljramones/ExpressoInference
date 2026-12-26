"""Build Magnitude harness template files (lane 0 only), as `mrig` does (magnitude_rig.templates.file).

Run inside the magnitude-fixtures environment:
  UV_PROJECT_ENVIRONMENT=~/.cache/expresso-bench/magnitude-fixtures-venv \
    uv run --frozen --project <magnitude>/inference/evaluation --package magnitude-fixtures \
    python build_templates.py OUT_DIR NAME [NAME ...]
Prints `NAME<TAB>PATH<TAB>SHA256` per template; files are stored by digest like the rig stores them.
"""
import sys
from pathlib import Path

from magnitude_fixtures import Template


def main() -> None:
    out = Path(sys.argv[1]).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[2:]:
        built = Template.parse(name).build(1)
        path = out / f"{built.digest[:16]}.json"
        if not path.is_file():
            staged = path.with_suffix(".tmp")
            staged.write_bytes(built.encode())
            staged.replace(path)
        print(f"{name}\t{path}\t{built.digest}")


if __name__ == "__main__":
    main()
