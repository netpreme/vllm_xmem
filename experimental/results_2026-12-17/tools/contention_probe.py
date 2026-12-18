"""Does a KV copy into GPU 0 slow down compute running on GPU 0?

No vLLM engine, no M-Tier server. Uses vLLM's own batch-copy op with the same
256 KiB fragments. Compute = fp16 matmuls on GPU 0. Copies of 10 GB x REP:
  cpu   : pinned CPU memory -> GPU 0             (what CPU offloading does)
  pull  : GPU 1 -> GPU 0, issued on GPU 0        (1-bank / striped)
  push  : GPU 1 -> GPU 0, issued on GPU 1        (7-GPU mode)
"""
import sys, time, statistics as st
import os as _os; sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "env", "runtime"))
import vllm_platform_override  # noqa: F401
import torch
from vllm import _custom_ops as ops
import vllm.v1.kv_offload.xmem.worker as xw

FRAG, NFRAG, REP = 262144, 38400, 3          # 10.07 GB per pass
SIZE = FRAG * NFRAG
torch.cuda.set_device(0)
dst = torch.empty(SIZE, dtype=torch.int8, device='cuda:0')
cpu = torch.empty(SIZE, dtype=torch.int8, pin_memory=True); cpu.random_(-128, 127)
with torch.cuda.device(1):
    xw._enable_peer_access(0)
    g1 = torch.empty(SIZE, dtype=torch.int8, device='cuda:1'); g1.random_(-128, 127)
xw._enable_peer_access(1)
a = torch.randn(8192, 8192, dtype=torch.float16, device='cuda:0')
b = torch.randn(8192, 8192, dtype=torch.float16, device='cuda:0')
sizes = torch.full((NFRAG,), FRAG, dtype=torch.int64)
offs = torch.arange(NFRAG, dtype=torch.int64) * FRAG
dptr = offs + dst.data_ptr()
SRC = {'cpu': offs + cpu.data_ptr(), 'pull': offs + g1.data_ptr(), 'push': offs + g1.data_ptr()}
streams = {'cpu': torch.cuda.Stream(device=0), 'pull': torch.cuda.Stream(device=0),
           'push': torch.cuda.Stream(device=1)}


def compute(n):
    for _ in range(n):
        torch.matmul(a, b)


def copy(kind):
    with torch.cuda.stream(streams[kind]):
        for _ in range(REP):
            ops.swap_blocks_batch(SRC[kind], dptr, sizes, is_src_access_order_any=True)
    torch.cuda.set_device(0)


def sync_all(kind=None):
    torch.cuda.synchronize(0)
    if kind:
        streams[kind].synchronize()


compute(20); [copy(k) or sync_all(k) for k in SRC]      # warm every path
t = time.perf_counter(); compute(20); sync_all(); per = (time.perf_counter() - t) / 20
gb = SIZE * REP / 1e9
print('one matmul %.1f ms' % (per * 1e3), flush=True)
for kind in SRC:
    t = time.perf_counter(); copy(kind); sync_all(kind); alone = time.perf_counter() - t
    n = max(4, int(alone / per))                           # compute about as long as the copy
    rows = []
    for _ in range(5):
        t = time.perf_counter(); compute(n); sync_all(); c_alone = time.perf_counter() - t
        t = time.perf_counter(); copy(kind); sync_all(kind); k_alone = time.perf_counter() - t
        t = time.perf_counter(); copy(kind); compute(n)
        torch.cuda.synchronize(0); c_both = time.perf_counter() - t
        streams[kind].synchronize(); both = time.perf_counter() - t
        rows.append((c_alone, k_alone, c_both, both))
    c, k, cb, bo = (st.median(r[i] for r in rows) for i in range(4))
    print('%-5s copy alone %.3f s (%3.0f GB/s) | compute alone %.3f s | together: compute done %.3f s, '
          'all done %.3f s | sum of alone %.3f s -> overlap saved %.0f%% of the shorter'
          % (kind, k, gb / k, c, cb, bo, c + k, 100 * (c + k - bo) / min(c, k)), flush=True)
    assert torch.equal(dst[:FRAG * 64].cpu(), (cpu if kind == 'cpu' else g1.cpu())[:FRAG * 64])
