"""Compare the Java tokenizer with the pinned llama.cpp CPU-only oracle, and the Unicode character classes with its classifier.

Build the oracle first (python3 oracle/build.py). Usage: python3 verify.py CHECKPOINT CLASSPATH [--receipt FILE] [--oracle DIR]
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
CHECKPOINT_SHA="667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29"
PIN=json.loads((REPO/"oracle/llama-cpp.json").read_text())


def sha(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def oracle_dir(given):
    if given:return Path(given)
    return Path(subprocess.check_output([sys.executable,REPO/"oracle/build.py","--print-dir"],text=True).strip())


def checked_tool(root,manifest,name):
    tool=root/"tools"/name
    if manifest["binaries"].get(f"tools/{name}")!=sha(tool):sys.exit(f"{tool} does not match {root}/build-manifest.json")
    return tool


def character_classes(tool):
    """The classifier's transitions must equal the table compiled into Llama3CharacterClasses."""
    native=[int(x) for x in subprocess.check_output([tool],text=True).split()]
    source=(REPO/"src/main/java/org/dynamisengine/nn/inference/llama31metal/Llama3CharacterClasses.java").read_text()
    table=[int(x) for x in re.findall(r"-?\d+",source.split("TRANSITIONS = {",1)[1].split("}",1)[0])]
    # The Java table begins with an explicit OTHER range at code point 0; the native list starts at the first transition.
    if table[1:]!=native and table!=native:sys.exit(f"character classes differ: {len(native)} native transitions, {len(table)} in Java")
    return len(native)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("checkpoint",type=Path);p.add_argument("classpath")
    p.add_argument("--receipt",type=Path);p.add_argument("--oracle",help="oracle directory (default: oracle/build.py --print-dir)")
    a=p.parse_args()
    if sha(a.checkpoint)!=CHECKPOINT_SHA:p.error("the pinned checkpoint is required")
    root=oracle_dir(a.oracle)
    manifest=json.loads((root/"build-manifest.json").read_text())
    if manifest["commit"]!=PIN["commit"]:p.error(f"oracle at {root} was built from {manifest['commit']}, not {PIN['commit']}")
    oracle=checked_tool(root,manifest,"tokenizer-oracle")
    transitions=character_classes(checked_tool(root,manifest,"character-ranges"))
    with TemporaryDirectory() as tmp:
        work=Path(tmp)
        subprocess.run([sys.executable,"-B",HERE/"cases.py",work/"inputs"],check=True)
        with (work/"native.log").open("wb") as log:
            subprocess.run([oracle,a.checkpoint,work/"inputs",work],check=True,stderr=log)
        (work/"pieces.sha256").write_text("".join(sha(work/f"pieces{i}.bin")+"\n" for i in (0,1)))
        result=subprocess.check_output(["java","-cp",a.classpath,"org.dynamisengine.nn.inference.llama31metal.TokenizerParity",
                                        a.checkpoint,work],text=True).strip()
        receipt=dict(result=result,checkpoint_sha256=CHECKPOINT_SHA,llama_cpp_commit=manifest["commit"],
                     tokenizer_oracle_sha256=manifest["binaries"]["tools/tokenizer-oracle"],character_class_transitions=transitions,
                     oracle_rows_sha256=sha(work/"oracle.tsv"),inputs_sha256=sha(work/"inputs"),
                     eog=(work/"eog.txt").read_text().splitlines(),token_pieces_sha256=(work/"pieces.sha256").read_text().splitlines())
        frozen=json.loads((HERE/"checkpoint-receipt.json").read_text())
        same=all(receipt[k]==frozen[k] for k in ("oracle_rows_sha256","inputs_sha256","eog","token_pieces_sha256"))
        receipt["matches_frozen_oracle_output"]=same
        if a.receipt:a.receipt.write_text(json.dumps(receipt,indent=2)+"\n")
        print(result+("; oracle output identical to the frozen receipt" if same else "; oracle output DIFFERS from the frozen receipt"))
