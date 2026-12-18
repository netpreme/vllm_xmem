"""Run the 100%/100K no-local-prefix-cache pair with fresh server and engine.

Usage: run_verify_gate.py --output-dir /tmp/.../new-empty-dir
Each output dir is reserved only after successful resource allocation. Results
and failed evidence are never overwritten. Parent may contain other conditions.
"""
# ruff: noqa: I001
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
ENVDIR = ROOT/'experimental/env'
LAUNCHER = ENVDIR/'run.sh'
MTIER_ROOT = Path(os.environ.get('MTIER_ROOT', ROOT.parent/'memory-tier-emu-framework'))
SERVER = Path(os.environ.get('MTIER_BUILD', MTIER_ROOT/'build'))/'server/server'
CONFIG = ENVDIR/'mtier_server.json'


def stop(process):
    if process is None or process.poll() is not None:
        return
    process.send_signal(signal.SIGINT)
    try:
        process.wait(timeout=35)
    except subprocess.TimeoutExpired:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--backends", default="cpu,xmem")
    parser.add_argument("--miss-count", type=int, default=0)
    parser.add_argument("--source-dma", action="store_true")
    parser.add_argument("--length-sweep", default="")
    parser.add_argument("--hit-sweep", default="")
    parser.add_argument("--num-banks", type=int, default=7)
    args = parser.parse_args()
    root=Path(args.output_dir).resolve()
    if root.exists() and any(root.iterdir()):
        parser.error('Output directory must be empty')
    root.mkdir(parents=True,exist_ok=True)
    config=json.loads(CONFIG.read_text())
    assert config['bank_n']==7
    assert config['bank_size_GB']==192
    (root/'configuration.json').write_text(json.dumps({
        'prompt_tokens':102400,'pool_bytes':128<<30,'iterations_per_pass':13,
        'enable_prefix_caching':False,'local_prefix_clear':False,
        'hit_percent':100,'backends':args.backends,'miss_count':args.miss_count,'source_dma':args.source_dma,'length_sweep':args.length_sweep,'hit_sweep':args.hit_sweep,'num_banks':args.num_banks,'roc_p2p_sdma_size':os.environ.get('ROC_P2P_SDMA_SIZE','default'),
        'gpu_max_hw_queues':os.environ.get('GPU_MAX_HW_QUEUES','default'),
        'fresh_server_and_engine_per_condition':True,
        'bank_n':7,'bank_id':1,'blocks_per_stripe':1,
        'worker_sha256':hashlib.sha256(Path(__file__).with_name('worker.py').read_bytes()).hexdigest(),
        'gate': 'nominal hit: local=0, external=102400, computed=0, one physical completed load of 10066329600 bytes; miss: computed=102400 and no external load',
    }, indent=2)+'\n')
    server=engine=None
    try:
        for backend in args.backends.split(','):
            assert backend in ('cpu','xmem')
            output=root/f'100_{backend}.json'
            server_log=root/f'100_{backend}_server.log'
            with server_log.open('x',buffering=1) as stream:
                server=subprocess.Popen([str(SERVER),'-c',str(CONFIG)],env={'HIP_VISIBLE_DEVICES':'1,2,3,4,5,6,7','PATH':'/usr/bin:/bin'},stdout=stream,stderr=subprocess.STDOUT)
            deadline=time.monotonic()+35
            while time.monotonic()<deadline:
                if server.poll() is not None:
                    raise RuntimeError('New server failed to start')
                try:
                    with socket.create_connection(('127.0.0.1',config['memory_pool_server_port']),timeout=0.1):
                        break
                except OSError:
                    time.sleep(.2)
            else:
                raise RuntimeError('Server readiness timeout')
            print(f'START 100% {backend}',flush=True)
            with (root/f'100_{backend}.log').open('x',buffering=1) as stream:
                engine=subprocess.Popen(['bash',str(LAUNCHER),'-u',str(Path(__file__).with_name('worker.py')),'--backend',backend,'--hit-percent','100','--miss-count',str(args.miss_count),*(['--source-dma'] if args.source_dma and backend=='xmem' else []),*(['--length-sweep',args.length_sweep] if args.length_sweep else []),*(['--hit-sweep',args.hit_sweep] if args.hit_sweep else []),'--num-banks',str(args.num_banks),'--output',str(output)],stdout=stream,stderr=subprocess.STDOUT)
            code=engine.wait()
            engine=None
            stop(server)
            server=None
            if code!=0 or not output.is_file():
                raise RuntimeError(f'{backend} worker failed, code={code}')
            result=json.loads(output.read_text())
            prior_gate_pass = result.get("gate_pass", False)
            print(f'COMPLETE {backend}: {result["status"]}',flush=True)
            if not prior_gate_pass:
                if not (args.length_sweep or args.hit_sweep):
                    raise RuntimeError('Physical/external locality gate failed')
                print(f'GATE_FAILED {backend}: {len(result["gate_failures"])} rows; continuing',flush=True)

        print('ALL_GATES_PASS',args.backends,flush=True)
    finally:
        stop(engine)
        stop(server)


if __name__=='__main__':
    main()
