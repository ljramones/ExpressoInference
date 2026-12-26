#!/usr/bin/env python3
"""Scratch copy of Magnitude (e2a4a733a) with three opt-in, environment-gated changes (NOT BUILT YET).

Why: on Metal, Magnitude's tuner and survey time a kernel over its point's "rotation" (up to
ROTATION_LAYERS = 4 real layers' weights for decode rows) and add NO cold copies, because cold copies
are sized from the backend's last-level cache and Metal reports none
(seismic/runtime/src/backends.rs `last_level_cache_bytes`: CUDA's L2 only; point.rs "Cold copies":
"A backend that reports no cache (Metal, Vulkan, the CPU route) gets none"). So its survey is neither
fully cold nor fully warm. The changes, each inert unless its variable is set:

  1. SEISMIC_METAL_LLC_BYTES=B  -> Metal reports a B-byte last-level cache, so every timed point adds
     cold copies until a pass reads >= 4 B distinct bytes (B = 64 MiB -> 256 MiB, the same as
     llama.cpp's rotated test-backend-ops). Cold survey.
  2. MAGNITUDE_ROTATION_LAYERS=N -> decode points rotate over N layers instead of 4 (N = 1: one weight
     re-read every call). Warm survey (with (1) unset).
  3. SEISMIC_COUNT_SCHEDULE=1   -> after encoding each Metal submission, print to stderr
     `seismic-schedule: levels=L launches=N timelines=T`: L dependency levels (one concurrent compute
     encoder per command buffer; a buffer memory barrier between consecutive levels, direct.rs
     GroupedState), N launches, T timeline boundaries (each opens a new command buffer).

  python3 -I make_magnitude_survey_patch.py --check MAGNITUDE_CHECKOUT      # verify anchors (reads only)
  python3 -I make_magnitude_survey_patch.py MAGNITUDE_CHECKOUT DEST          # export HEAD + patch (after W3)

DEST gets `git archive HEAD inference` of the checkout (the checkout itself is not touched), then
build with the isolated toolchain (prints the command). Its harness serves only the surveys and the
level count; the timed runs keep the unpatched build.
"""
import subprocess
import sys
from pathlib import Path

PATCHES = [
    ("inference/seismic/runtime/src/backends.rs",
     "            Self::Cuda(device) => Some(device.device_description().device_info().properties.l2_bytes.get()),\n            _ => None,\n",
     "            Self::Cuda(device) => Some(device.device_description().device_info().properties.l2_bytes.get()),\n"
     "            // phase3-anchor scratch patch: an opt-in Metal cache size, so cold copies are placed.\n"
     "            #[cfg(target_os = \"macos\")]\n"
     "            Self::Metal(_) => std::env::var(\"SEISMIC_METAL_LLC_BYTES\").ok().and_then(|v| v.parse().ok()),\n"
     "            _ => None,\n"),
    ("inference/engine/executor/src/native/tuning/mod.rs",
     "        let layers = if point.rows <= STREAMING_ROWS {\n            ROTATION_LAYERS\n        } else {\n",
     "        let layers = if point.rows <= STREAMING_ROWS {\n"
     "            // phase3-anchor scratch patch: an opt-in rotation depth (1 = warm).\n"
     "            std::env::var(\"MAGNITUDE_ROTATION_LAYERS\").ok().and_then(|v| v.parse().ok()).unwrap_or(ROTATION_LAYERS)\n"
     "        } else {\n"),
    ("inference/seismic/runtime/src/native/mod.rs",
     "            let mut encode_all = |batch: &mut seismic_metal::DirectBatch| {\n",
     "            // phase3-anchor scratch patch: levels, launches and timelines of this submission.\n"
     "            let schedule_counts = std::cell::Cell::new((0usize, 0usize, 0usize));\n"
     "            let mut encode_all = |batch: &mut seismic_metal::DirectBatch| {\n"),
    ("inference/seismic/runtime/src/native/mod.rs",
     "                                hazard::Scheduled::Level(launches) => batch.group(launches),\n",
     "                                hazard::Scheduled::Level(launches) => {\n"
     "                                    let (l, n, t) = schedule_counts.get();\n"
     "                                    schedule_counts.set((l + 1, n + launches, t));\n"
     "                                    batch.group(launches)\n"
     "                                }\n"),
    ("inference/seismic/runtime/src/native/mod.rs",
     "                                hazard::Scheduled::Timelines(boundary) => {\n                                    timelines(batch, boundary)?\n                                }\n",
     "                                hazard::Scheduled::Timelines(boundary) => {\n"
     "                                    let (l, n, t) = schedule_counts.get();\n"
     "                                    schedule_counts.set((l, n, t + 1));\n"
     "                                    timelines(batch, boundary)?\n"
     "                                }\n"),
    ("inference/seismic/runtime/src/native/mod.rs",
     "            match encode_all(&mut batch) {\n                Ok(()) => {\n",
     "            match encode_all(&mut batch) {\n                Ok(()) => {\n"
     "                    if std::env::var_os(\"SEISMIC_COUNT_SCHEDULE\").is_some() {\n"
     "                        let (l, n, t) = schedule_counts.get();\n"
     "                        eprintln!(\"seismic-schedule: levels={l} launches={n} timelines={t}\");\n"
     "                    }\n"),
]


def apply(root: Path, write: bool) -> None:
    texts = {}
    for rel, old, new in PATCHES:
        path = root / rel
        text = texts.get(rel, path.read_text())
        count = text.count(old)
        assert count == 1, f"{rel}: anchor found {count} times: {old[:70]!r}"
        texts[rel] = text.replace(old, new)
    if write:
        for rel, text in texts.items():
            (root / rel).write_text(text)
    print(f"{'patched' if write else 'anchors ok in'} {root} ({len(PATCHES)} edits in {len(texts)} files)")


if __name__ == "__main__":
    if sys.argv[1] == "--check":
        apply(Path(sys.argv[2]), write=False)
        sys.exit(0)
    checkout, dest = Path(sys.argv[1]), Path(sys.argv[2])
    if dest.exists():
        sys.exit(f"{dest} exists; remove it first")
    dest.mkdir(parents=True)
    head = subprocess.run(["git", "-C", str(checkout), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    archive = subprocess.run(["git", "-C", str(checkout), "archive", "--format=tar", "HEAD", "inference"], capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(dest)], input=archive, check=True)
    (dest / "SOURCE_COMMIT").write_text(head + "\n")
    apply(dest, write=True)
    rust = Path.home() / ".cache/expresso-bench/rust"
    print("build (after W3 done):")
    print(f"  cd {dest}/inference && RUSTUP_HOME={rust}/rustup CARGO_HOME={rust}/cargo PATH={rust}/cargo/bin:/usr/bin:/bin "
          "cargo build --release --locked -p magnitude-harness")
    print(f"  binary: {dest}/inference/target/release/magnitude-harness  (set MAG_PATCHED_HARNESS to it in run-anchor.sh)")
