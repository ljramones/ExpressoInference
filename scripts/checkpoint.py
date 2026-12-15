"""Time the packaged Java session on frozen token IDs and check each retained vector against independent references."""
import argparse
from array import array
import csv
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from benchmark_lock import INHERITED_FD, LOCK_PATH

MODULE=Path(__file__).resolve().parents[1]


def logits(path):
    raw=path.read_bytes()
    if len(raw)!=128256*4: raise ValueError("Invalid vocabulary vector "+str(path))
    z=array('f')
    z.frombytes(raw)
    if sys.byteorder!='little': z.byteswap()
    if not all(math.isfinite(x) for x in z): raise ValueError("Nonfinite logits "+str(path))
    return z


def compare(a,b):
    err=[float(y)-x for x,y in zip(a,b,strict=True)]
    rms=math.sqrt(math.fsum(x*x for x in err)/len(err))
    ma,mb=max(a),max(b)
    lza=ma+math.log(math.fsum(math.exp(x-ma) for x in a))
    lzb=mb+math.log(math.fsum(math.exp(x-mb) for x in b))
    kl=math.fsum(math.exp(x-lza)*(x-y+lzb-lza) for x,y in zip(a,b,strict=True))
    ta=sorted(range(len(a)),key=a.__getitem__,reverse=True)[:10]
    tb=sorted(range(len(b)),key=b.__getitem__,reverse=True)[:10]
    ab=max(map(abs,err))
    return dict(max_abs=ab,rms=rms,kl_nats=kl,top1_match=ta[0]==tb[0],top10_overlap=len(set(ta)&set(tb)),
                passed=ab<=1 and rms<=.15 and kl<=.01 and ta[0] in tb[:5] and tb[0] in ta[:5])


class MissingInput(Exception):
    """A gate input file that doesn't exist: never a logit difference, never skipped."""


def require(path,what):
    if not path.is_file():
        raise MissingInput(f'Missing {what}: {path} (an absent file, not a logit difference)')
    return path


def score_capture(a):
    report={}
    required={a.depth-1,a.depth,a.depth+63,a.depth+64,a.depth+127}
    extra={0,63,64,511} if a.depth==4096 else set()
    # Every position is checked against every input given; an absent file stops the gate with its own message.
    for pos in sorted(required|extra):
        name=f'logits-{pos}.f32'
        data=require(a.out/name,'engine logits from this run').read_bytes()
        row=dict(result_sha256=sha256(data).hexdigest())
        row.update(compare(logits(require(a.reference/name,'llama.cpp reference logits')),logits(a.out/name)))
        if a.runner_reference:
            row['runner_bit_identical']=data==require(a.runner_reference/name,'engine capture logits').read_bytes()
        report[str(pos)]=row
    (a.out/'agreement.json').write_text(json.dumps(report,indent=2)+'\n')
    # every position carries its verdict: a missing key is a failure, never a pass (guards fail closed)
    if not report or any(not (r['passed'] and (r['runner_bit_identical'] if a.runner_reference else True)) for r in report.values()):
        raise ValueError('Public-session logit gate failed')


def require_benchmark_lock():
    """The GPU lock must be held through the inherited descriptor (scripts/with-benchmark-lock.py): the descriptor names
    the lock file, and a non-blocking flock on it succeeds (a no-op for the holder; it fails if another process holds it)."""
    fd=int(os.environ[INHERITED_FD])
    if not os.path.samestat(os.fstat(fd),os.stat(LOCK_PATH)):
        raise ValueError(f'{INHERITED_FD}={fd} is not {LOCK_PATH}: run under scripts/with-benchmark-lock.py')
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        raise ValueError(f'{LOCK_PATH} is held by another process, not through {INHERITED_FD}') from None


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--tokens',type=Path,required=True)
    p.add_argument('--depth',type=int,choices=(4096,32768),required=True)
    p.add_argument('--precision',choices=('packed','direct'),required=True)
    p.add_argument('--reference',type=Path,required=True,help='llama.cpp logits-{position}.f32')
    p.add_argument('--runner-reference',type=Path,help='Same precision prior experimental NNJava capture; checks exact bytes')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--cycles',type=int,default=2)
    p.add_argument('--seconds',type=float,default=0)
    p.add_argument('--generation-cycles',type=int,default=2)
    p.add_argument('--generation-seconds',type=float,default=0)
    a=p.parse_args()
    require_benchmark_lock()
    cpfile=MODULE/'target/runtime-cp.txt'
    jars=[j for j in (MODULE/'target').glob('expresso-inference-*.jar') if not j.name.endswith('-sources.jar')]
    if len(jars)!=1 or not cpfile.is_file(): raise ValueError('Build public module and generate target/runtime-cp.txt')
    a.out.mkdir(parents=True,exist_ok=False)
    cls=a.out/'example-classes'
    cls.mkdir()
    cp=os.pathsep.join([str(jars[0]),cpfile.read_text().strip()])
    subprocess.run(['javac','--release','25','-cp',cp,'-d',cls,MODULE/'examples/CheckpointRun.java'],check=True)
    command=['java','--enable-native-access=ALL-UNNAMED','-Xmx10g','-cp',str(cls)+os.pathsep+cp,'CheckpointRun',
                    str(a.model.resolve()),str(a.tokens.resolve()),str(a.depth),str(a.cycles),str(a.seconds),a.precision,str(a.out),str(a.generation_cycles),str(a.generation_seconds)]
    with a.model.open('rb') as f:
        from hashlib import file_digest
        modelhash=file_digest(f,'sha256').hexdigest()
    if modelhash!='667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29': raise ValueError('Unexpected fixture checkpoint')
    metadata=dict(model_sha256=modelhash,token_sha256=sha256(a.tokens.read_bytes()).hexdigest(),argv=command,
                  jar_sha256=sha256(jars[0].read_bytes()).hexdigest(),
                  runtime_jars={Path(p).name:sha256(Path(p).read_bytes()).hexdigest() for p in cpfile.read_text().strip().split(os.pathsep)},
                  revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=MODULE,text=True).strip())
    (a.out/'environment.json').write_text(json.dumps(metadata,indent=2)+'\n')
    with (a.out/'process.log').open('w') as log:
        env=dict(os.environ,NNJAVA_EXPECT_HOST_GATE='1')
        with subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,env=env) as process:
            try:
                marker=process.stdout.readline().strip()
                if marker!='CAPTURE_READY': raise ValueError('Missing public capture completion: '+marker)
                score_capture(a)
                process.stdin.write('PASS\n')
                process.stdin.flush()
                for line in process.stdout: log.write(line)
            finally:
                process.stdin.close()
            if process.wait()!=0: raise ValueError('Public consumer failed; see process.log')
    if (a.out/'completed').read_text().strip()!='ok':raise ValueError('Incomplete public run')
    with (a.out/'trajectories.csv').open() as f: tr=list(csv.DictReader(f))
    count=sum(int(r['tokens']) for r in tr)
    ns=sum(int(r['wall_ns']) for r in tr)
    summary=dict(cycles=len(tr),tokens=count,mean_ms=ns/(count*1e6),tok_s=count*1e9/ns)
    with (a.out/'generation-trajectories.csv').open() as f: gen=list(csv.DictReader(f))
    with (a.out/'generation-steps.csv').open() as f: generated_steps=list(csv.DictReader(f))
    cursor=0
    for index,g in enumerate(gen,1):
        n=int(g['tokens']); ns_g=int(g['wall_ns'])
        group=generated_steps[cursor:cursor+n]; cursor+=n
        if not (1<=n<=128 and int(g['start_depth'])==a.depth and int(g['cycle'])==index
                and len(group)==n and all(int(x['position'])==a.depth+j and int(x['cycle'])==index for j,x in enumerate(group))
                and sum(int(x['complete_step_ns']) for x in group)<=ns_g):
            raise ValueError('Invalid sampled trajectory')
        if (g['ended_eog']=='true')!=(int(group[-1]['token_id']) in (128001,128008,128009)):
            raise ValueError('Incorrect end-of-generation count')
        if n<128 and g['ended_eog']!='true': raise ValueError('Early sampled termination')
    if len(gen)<a.generation_cycles or cursor!=len(generated_steps): raise ValueError('Generation measurement incomplete')
    generated_ns=sum(int(g['wall_ns']) for g in gen)
    summary['generation']=dict(cycles=len(gen),tokens=cursor,eog_stops=sum(g['ended_eog']=='true' for g in gen),
                               tok_s=cursor*1e9/generated_ns,mean_complete_step_ms=generated_ns/(cursor*1e6),
                               mean_first_select_ms=sum(int(g['first_select_ns']) for g in gen)/(len(gen)*1e6),
                               mean_first_complete_ms=sum(int(g['first_complete_step_ns']) for g in gen)/(len(gen)*1e6))
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary)


if __name__=='__main__':main()
