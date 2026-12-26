"""Regenerate the llama.cpp tokenizer oracle into a durable directory and check it against a committed receipt.

Same steps as nnjava-gguf-metal/src/test/tokenizer/verify.py, except the installed libllama hash is recorded instead of
required; the regenerated oracle is accepted only if its rows, inputs and token pieces hash to the committed receipt.
"""
import hashlib, json, subprocess, sys
from pathlib import Path
here, checkpoint, out, receipt = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), json.loads(Path(sys.argv[4]).read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
out.mkdir(parents=True, exist_ok=False)
subprocess.run([sys.executable,"-B",here/"cases.py",out/"inputs"],check=True)
subprocess.run(["clang++","-std=c++17","-O2","-Wall","-Wextra","-Werror","-I/opt/homebrew/include","-L/opt/homebrew/lib",
                "-Wl,-rpath,/opt/homebrew/lib",here/"oracle.cpp","-lllama","-lggml","-lggml-base","-o",out/"oracle"],check=True)
with (out/"native.log").open("wb") as log:
    subprocess.run([out/"oracle",checkpoint,out/"inputs",out],check=True,stderr=log)
(out/"pieces.sha256").write_text("".join(sha(out/f"pieces{i}.bin")+"\n" for i in (0,1)))
got=dict(oracle_rows_sha256=sha(out/"oracle.tsv"), inputs_sha256=sha(out/"inputs"),
         eog=(out/"eog.txt").read_text().splitlines(), token_pieces_sha256=[sha(out/f"pieces{i}.bin") for i in (0,1)],
         libllama_sha256_used=sha(Path("/opt/homebrew/opt/llama.cpp/lib/libllama.dylib")))
checks={k: got[k]==receipt[k] for k in ("oracle_rows_sha256","inputs_sha256","eog","token_pieces_sha256")}
got["matches_committed_receipt"]=checks
(out/"regeneration.json").write_text(json.dumps(got,indent=2)+"\n")
print(json.dumps(checks)); sys.exit(0 if all(checks.values()) else 1)
