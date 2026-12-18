"""Drive the real XMemOffloadingWorker with the 100K load shape; no model."""
import sys, time, json, statistics as st
import os as _os; sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "env", "runtime"))
import vllm_platform_override
import numpy as np, torch
from vllm.v1.kv_offload.base import CanonicalKVCaches, CanonicalKVCacheTensor, CanonicalKVCacheRef, GPULoadStoreSpec
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.xmem.worker import XMemOffloadingWorker
LAYERS,PAGE,N=48,262144,800
torch.cuda.set_device(0)
gpu=[torch.empty((2*N,PAGE),dtype=torch.int8,device='cuda') for _ in range(LAYERS)]
for i,t in enumerate(gpu): t.random_(-128,127)
kv=CanonicalKVCaches([CanonicalKVCacheTensor(t,PAGE) for t in gpu],[[CanonicalKVCacheRef(i,PAGE) for i in range(LAYERS)]])
import os, subprocess, re, xmem
def vram():
    out=subprocess.run(['/opt/rocm/bin/rocm-smi','--showmeminfo','vram'],capture_output=True,text=True).stdout
    return [int(x) for x in re.findall(r'Used Memory \(B\): (\d+)',out)]
if os.environ.get('CHECK_MAP'):
    for b in (0,3):
        v0=vram(); t=xmem.allocate(dims=(1,4<<30),dtype=torch.int8,bank_id=b); v1=vram()
        print('MAP server bank',b,'-> client GPU',max(range(8),key=lambda i:v1[i]-v0[i]),'(+%.1f GiB)'%(max(v1[i]-v0[i] for i in range(8))/2**30),flush=True); del t
OFF=os.environ.get('OFFSET'); OFF=None if OFF is None else int(OFF)
print('source_dma_device_offset',OFF,flush=True)
w=XMemOffloadingWorker(kv,1,2*N,1,7,1,source_dma_device_offset=OFF)
if OFF is not None:
    import vllm.v1.kv_offload.xmem.worker as xw
    xw._PEER_ACCESS_ENABLED.clear()
    with torch.cuda.device(2): xw._enable_peer_access(0)
    torch.cuda.synchronize(); torch.zeros(4,device="cuda").sum().item(); print("repeat_enable_ok",flush=True)
print('bank_devices',w._load_handler._bank_devices,flush=True)
rng=np.random.default_rng(0)
ext=list(range(N)); src=rng.permutation(N).tolist(); dst=(N+rng.permutation(N)).tolist()
def spec(b): return GPULoadStoreSpec(b,group_sizes=[N],block_indices=[0])
def run(load,j):
    h=w._load_handler if load else w._store_handler
    torch.cuda.synchronize(); t0=time.perf_counter()
    (w.submit_load(j,CPULoadStoreSpec(ext),spec(dst)) if load else w.submit_store(j,spec(src),CPULoadStoreSpec(ext)))
    sub=(time.perf_counter()-t0)*1e3; tr=h._transfers[-1]; w.wait({j}); wall=(time.perf_counter()-t0)*1e3
    tot=tr.start_event.elapsed_time(tr.end_event)
    try: ends=[tr.start_event.elapsed_time(d) for d in tr.dependencies]
    except Exception as e: ends=[type(e).__name__]
    r=w.get_finished(); assert len(r)==1 and r[0].transfer_size==N*LAYERS*PAGE
    return tot,sub,wall,ends
run(False,0)
s=[run(False,i) for i in range(1,6)]
import vllm.v1.kv_offload.xmem.worker as xw2
_orig=xw2.ops.swap_blocks_batch; calls=[]
def timed(*a,**k):
    t=time.perf_counter(); r=_orig(*a,**k); calls.append(((time.perf_counter()-t)*1e3,torch.cuda.current_device(),len(a[0]))); return r
xw2.ops.swap_blocks_batch=timed
if os.environ.get('WARM'):
    t=time.perf_counter(); w.submit_load(50,CPULoadStoreSpec(list(range(7))),GPULoadStoreSpec(dst[:7],group_sizes=[7],block_indices=[0])); w.wait({50}); w.get_finished()
    print('WARMUP 7-block load (one block per bank): %.1f ms'%((time.perf_counter()-t)*1e3),[(round(c[0],1),c[1]) for c in calls],flush=True); calls.clear()
os.write(1,b"MARK_FIRST_LOAD_START\n")
first=run(True,100)
os.write(1,b"MARK_FIRST_LOAD_END\n")
print('FIRST LOAD per-bank copy call (ms, device, ops):',[(round(c[0],1),c[1],c[2]) for c in calls],flush=True); calls.clear()
second=run(True,101)
os.write(1,b"MARK_SECOND_LOAD_END\n")
print('SECOND LOAD per-bank copy call:',[(round(c[0],1),c[1]) for c in calls],flush=True)
xw2.ops.swap_blocks_batch=_orig
rows=[first,second]+[run(True,102+i) for i in range(28)]
ok=all(torch.equal(t[src],t[dst]) for t in gpu)
for t in gpu: t[dst]=0
run(True,999); ok=ok and all(torch.equal(t[src],t[dst]) for t in gpu)
gb=N*LAYERS*PAGE/1e9
for r in rows[:4]: print('load %.1f ms submit %.1f wall %.1f bank_end'%r[:3],[x if isinstance(x,str) else round(x,1) for x in r[3]])
tt=[r[0] for r in rows[1:]]
print('SUMMARY load median %.1f min %.1f max %.1f ms => %.0f GB/s; submit %.1f; store median %.1f ms; data_ok %s'%(st.median(tt),min(tt),max(tt),gb/st.median(tt)*1e3,st.median(r[1] for r in rows),st.median(r[0] for r in s),ok),flush=True)
