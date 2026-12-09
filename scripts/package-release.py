#!/usr/bin/env python3
"""Package the staged file Maven repository as a reproducible GitHub release bundle."""
import datetime
import hashlib
from pathlib import Path
import re
import shutil
import sys
import xml.etree.ElementTree as ET
import zipfile

version, repository_arg = sys.argv[1:]
repository = Path(repository_arg).resolve()
out = repository.parent
root = Path(__file__).resolve().parents[1]
stamp = ET.parse(root / "pom.xml").getroot().find("{*}properties/{*}project.build.outputTimestamp").text
release_time = datetime.datetime.fromisoformat(stamp)
entry_time = release_time.utctimetuple()[:6]
artifact = "expresso-inference"
module = "org.dynamisengine.expresso.inference"
folder = repository / "org/dynamisengine" / artifact / version
pom_file, jar, sources = (folder / f"{artifact}-{version}{suffix}" for suffix in (".pom", ".jar", "-sources.jar"))
for file in (pom_file, jar, sources):
    if not file.is_file():
        raise SystemExit(f"Missing release artifact: {file}")
pom_version = ET.parse(pom_file).getroot().find("{*}version")
if pom_version is None or pom_version.text != version:
    raise SystemExit(f"Mismatched version in {pom_file}")
with zipfile.ZipFile(jar) as jar_file:
    manifest = jar_file.read("META-INF/MANIFEST.MF").decode()
if f"Automatic-Module-Name: {module}" not in manifest.splitlines():
    raise SystemExit(f"{jar.name} does not name its automatic module {module}")

# The runtime bundles CI builds and tests against, with the SHA-256 each is installed by.
runtime = re.findall(r"^install_bundle (\S+) (\S+) (\S+) ([0-9a-f]{64})$",
                     (root / ".github/scripts/install-bundles.sh").read_text(), re.MULTILINE)
if not runtime:
    raise SystemExit("No runtime bundles found in .github/scripts/install-bundles.sh")
runtime_lines = "".join(f"  https://github.com/ljramones/{project}/releases/download/v{v}/{name}-{v}-maven.zip\n"
                        f"    SHA-256 {sha}\n" for project, name, v, sha in runtime)

readme = f"""ExpressoInference {version}

Standalone Java inference engine for the Llama 3.1 8B Instruct Q4_K_M GGUF on Apple Metal.
This Maven repository bundle is distributed through GitHub, not Maven Central. Requires JDK 25.

  org.dynamisengine:{artifact}:{version}  (JPMS automatic module {module})

Install with `sh install.sh`, or use this directory's repository/ folder as a Maven file repository.
Install the runtime bundles first, verifying each SHA-256:
{runtime_lines}"""
install = f"""#!/bin/sh
set -eu
bundle=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
base="$bundle/repository/org/dynamisengine/{artifact}/{version}/{artifact}-{version}"
mvn org.apache.maven.plugins:maven-install-plugin:3.1.4:install-file "-Dfile=$base.jar" "-DpomFile=$base.pom" \\
  "-Dsources=$base-sources.jar" "$@"
"""
archive = out / f"{artifact}-{version}-maven.zip"
with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
    prefix = f"{artifact}-{version}/"

    def entry(name, data, mode=0o644):
        info = zipfile.ZipInfo(prefix + name, entry_time)
        info.create_system = 3
        info.external_attr = (0o100000 | mode) << 16
        bundle.writestr(info, data, zipfile.ZIP_DEFLATED)

    entry("README.txt", readme)
    entry("install.sh", install, 0o755)
    for file in sorted(repository.rglob("*")):
        if not file.is_file():
            continue
        name = "repository/" + file.relative_to(repository).as_posix()
        if file.name == "maven-metadata.xml":
            # Maven writes the local deployment time here, even for an immutable version.
            data = re.sub(rb"<lastUpdated>\d+</lastUpdated>",
                          release_time.strftime("<lastUpdated>%Y%m%d%H%M%S</lastUpdated>").encode(), file.read_bytes())
            entry(name, data)
            for digest in ("md5", "sha1", "sha256", "sha512"):
                if file.with_suffix(".xml." + digest).exists():
                    entry(name + "." + digest, hashlib.new(digest, data).hexdigest())
        elif not file.name.startswith("maven-metadata.xml."):
            entry(name, file.read_bytes())

shutil.copy2(jar, out / jar.name)
assets = [archive, out / jar.name]
(out / "SHA256SUMS").write_text("".join(f"{hashlib.sha256(a.read_bytes()).hexdigest()}  {a.name}\n" for a in assets))
print((out / "SHA256SUMS").read_text(), end="")
