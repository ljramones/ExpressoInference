"""Deploy the pinned private DynamisGPU runtime JARs into a Maven repository.

ExpressoInference depends on a DynamisGPU build that is not yet released: the three
artifacts built from DynamisGPU commit 102dea77528b16c2d7e69235a6b7fa4507eeec62 and
measured in the Step 21-24 campaigns. This script accepts only those exact bytes
(SHA-256 below) and deploys them under the version in pom.xml, so a consumer resolves
them through ordinary Maven repository lookup instead of a local file path.

    python3 scripts/stage-runtime.py --jars DIRECTORY --url file:///absolute/staging-repository

DIRECTORY must contain the three files named in PINNED. Use scripts/local-runtime.py
instead to package a DynamisGPU checkout that you built yourself.
"""
import argparse
from hashlib import sha256
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

PINNED = {
    'dynamis-gpu-api': ('dynamis-gpu-api-1.15.0-step18-rope-SNAPSHOT.jar',
                        '193397b3c067489e8e06867204ffa3d36885f42f537a4443dd27255a91f7292a'),
    'dynamis-gpu-metal': ('dynamis-gpu-metal-1.15.0-step17-SNAPSHOT.jar',
                          '9b4bc32619fb9f7db5226c5cb962ff74bb5be254c14e253077cdbf5aeeb66e83'),
    'dynamis-gpu-primitives': ('dynamis-gpu-primitives-step21-both.jar',
                               '6c914846fbc8859531cbe30902a0cf64570284b08dc85cb824ef34cae42af8fc'),
}

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--jars', type=Path, required=True)
parser.add_argument('--url', required=True, help='Maven repository URL, for example file:///tmp/staging')
parser.add_argument('--repository-id', default='expresso-staging')
parser.add_argument('--local-repository', type=Path,
                    help='Maven local repository for the deploy run (default: a temporary one, so ~/.m2 is untouched)')
args = parser.parse_args()

pom = Path(__file__).resolve().parents[1] / 'pom.xml'
version = ET.parse(pom).findtext('{*}properties/{*}dynamisgpu.version')
scratch = TemporaryDirectory()
local = args.local_repository or Path(scratch.name)
for artifact, (name, digest) in PINNED.items():
    jar = args.jars / name
    actual = sha256(jar.read_bytes()).hexdigest()
    if actual != digest:
        raise SystemExit(f'{jar}: SHA-256 {actual} differs from the pinned {digest}')
    run(['mvn', '-B', '-q', '-f', str(pom), f'-Dmaven.repo.local={local}',
         'org.apache.maven.plugins:maven-deploy-plugin:3.1.4:deploy-file',
         '-DgroupId=org.dynamisengine', f'-DartifactId={artifact}', f'-Dversion={version}', '-Dpackaging=jar',
         '-DgeneratePom=true', f'-Dfile={jar}', f'-Durl={args.url}', f'-DrepositoryId={args.repository_id}'],
        check=True)
    print(f'org.dynamisengine:{artifact}:{version}  sha256={digest}')
