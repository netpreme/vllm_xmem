"""No GPU mock tests for the benchmark's native hook calling conventions."""
# ruff: noqa: I001
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import os as _os; sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "env", "runtime"))
import vllm_platform_override  # noqa: F401
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import worker as w
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import OffloadingConnectorScheduler
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import OffloadingConnectorWorker
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import OffloadingWorkerMetadata, TransferJob, OffloadingConnectorMetadata
from vllm.v1.kv_offload.base import TransferResult, BlockIDsLoadStoreSpec, GPULoadStoreSpec
from vllm.v1.worker.worker_base import WorkerBase
from vllm.v1.engine.core import EngineCore
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
import msgspec


class Spec:
    def __init__(self, block_ids):
        self.block_ids=block_ids


class Manager(CPUOffloadingManager):
    def __init__(self):
        super().__init__(800)
        self._policy=SimpleNamespace(get=lambda k: SimpleNamespace(is_ready=True))

    def has_pending_work(self):
        return False


def main():
    with TemporaryDirectory() as directory:
        audit=w.NativeAudit(directory+'/trace.jsonl','cpu')
        audit.phase='external_1'
        assert isinstance(audit,w.NativeAudit)
        request=SimpleNamespace(prompt_token_ids=[0,3]+[3]*(w.PROMPT_SIZE-2),block_hashes=[i.to_bytes(32,'little') for i in range(800)],request_id='req0')
        audit.new_request_original=lambda conn,req:'native_new_return'
        # Call every hook on an INSTANCE, exactly as vLLM does. Calling through
        # the class with an explicit first argument hides binding errors.
        sched=object.__new__(OffloadingConnectorScheduler)
        assert sched.on_new_request(request)=='native_new_return'
        assert audit.requests['req0']==(0,3)
        assert len(audit.target_keys[(0,3)])==800
        job=TransferJob(req_id='req0',src_spec=Spec(list(range(800))),dst_spec=Spec(list(range(800))))
        sched._current_batch_load_jobs={4:job}
        audit.alloc_original=lambda conn,req,blocks,tokens:'native_alloc_return'
        assert sched.update_state_after_alloc(request,None,w.PROMPT_SIZE)=='native_alloc_return'
        assert audit.loads[4]['external_blocks']==800
        audit.metadata_original=lambda conn,output:OffloadingConnectorMetadata(load_jobs={},store_jobs={5:TransferJob(req_id='req0',src_spec=Spec(list(range(800))),dst_spec=Spec(list(range(800))))})
        metadata=sched.build_connector_meta(SimpleNamespace())
        assert isinstance(metadata,OffloadingConnectorMetadata)
        assert audit.stores[5]['external_blocks']==800
        native=lambda:[TransferResult(4,True,w.FULL_BYTES,0.018),TransferResult(5,True,w.FULL_BYTES,0.017)]
        physical_worker=object.__new__(OffloadingConnectorWorker)
        physical_worker.worker=SimpleNamespace(get_finished=native)
        physical_worker._load_jobs={4:'req0'}
        physical_worker._connector_worker_meta=OffloadingWorkerMetadata()
        assert physical_worker.get_finished(set())==(set(),{'req0'})
        assert physical_worker.worker.get_finished is native
        assert len(audit.rows['req0']['load_transfers'])==1
        assert audit.rows['req0']['load_transfers'][0]['bytes']==w.FULL_BYTES
        scheduler=SimpleNamespace(manager=Manager(),_jobs={},_req_status={},has_pending_push_work=lambda:False)
        connector=SimpleNamespace(connector_scheduler=scheduler,has_pending_push_work=lambda:False)
        core=object.__new__(EngineCore)
        core.scheduler=SimpleNamespace(get_kv_connector=lambda:connector,has_requests=lambda:False)
        core.vllm_config=SimpleNamespace(cache_config=SimpleNamespace(enable_prefix_caching=False))
        status=core.external_audit_status()
        assert status['target_statuses']['[0, 3]']['ready']==800
        msgspec.msgpack.encode(status)
        assert status['prefix_cache_enabled'] is False
        # Client <-> EngineCore utilities, with the engine's own argument conversion.
        from vllm.v1.engine.core import EngineCoreProc
        assert issubclass(EngineCoreProc,EngineCore)
        args=EngineCoreProc._convert_msgspec_args(core.external_audit_set_phase,('external_2',))
        assert core.external_audit_set_phase(*args)=='external_2' and audit.phase=='external_2'
        proof=core.external_audit_request('req0')
        assert proof['signature']==[0,3] and proof['phase']=='external_1'
        assert proof['load_transfers'][0]['bytes']==w.FULL_BYTES
        msgspec.msgpack.decode(msgspec.msgpack.encode(proof))
        assert core.external_audit_request('missing') is None
        for idx in range(128):
            req=SimpleNamespace(request_id=f'additional_{idx}',prompt_token_ids=[0,3]+[3]*(w.PROMPT_SIZE-2),block_hashes=[])
            # key mapping is exercised above; this checks per-request map scaling
            audit.requests[req.request_id]=(0,3)
            audit.rows[req.request_id]={'load_transfers':[]}
        assert len(audit.rows)==129
        print('MOCK_NATIVE_HOOK_AND_PROOF_TESTS_PASS')


if __name__=='__main__':
    main()
