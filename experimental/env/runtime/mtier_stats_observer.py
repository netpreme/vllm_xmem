"""Optional read-only diagnostics.  Never called unless MTIER_DIAG_DIR is set."""
import json
import os
from collections import Counter
from pathlib import Path


def install():
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        OffloadingConnectorScheduler)
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
        OffloadingConnectorWorker)
    from vllm.v1.kv_offload.cpu import CPUOffloadingSpec

    path = Path(os.environ["MTIER_DIAG_DIR"])
    path.mkdir(parents=True, exist_ok=True)

    def phase():
        try:
            return (path / "phase").read_text()
        except FileNotFoundError:
            return "init"

    def write(rows):
        with (path / f"engine-{os.getpid()}.jsonl").open("a") as f:
            for row in rows:
                row["phase"] = phase()
                f.write(json.dumps(row) + "\n")
            f.flush()


    original_manager = CPUOffloadingSpec.get_manager
    def manager(self):
        result = original_manager(self)
        write([{"logical_remote_blocks": self.num_blocks}])
        return result
    CPUOffloadingSpec.get_manager = manager

    original_update = OffloadingConnectorScheduler.update_connector_output
    def updated(self, connector_output):
        stats = connector_output.kv_connector_stats
        rows = []
        if stats:
            for direction, points in stats.data.items():
                rows.append({
                    "reported_direction": direction,
                    "jobs": len(points),
                    "bytes": sum(p["op_size"] if isinstance(p, dict) else p.op_size for p in points),
                    "seconds": sum(p["op_time"] if isinstance(p, dict) else p.op_time for p in points),
                })
        rows.append({"completed_load_jobs": len(connector_output.finished_recving or ()),
                     "completed_store_jobs": len(connector_output.finished_sending or ())})
        write(rows)
        return original_update(self, connector_output)
    OffloadingConnectorScheduler.update_connector_output = updated

    original_finished = OffloadingConnectorWorker.get_finished
    def finished(self, finished_request_ids):
        result = original_finished(self, finished_request_ids)
        rows = []
        for direction, points in self.kv_connector_stats.data.items():
            if points:
                rows.append({"worker_direction": direction, "jobs": len(points),
                             "bytes": sum(p.op_size for p in points),
                             "seconds": sum(p.op_time for p in points)})
        if rows:
            write(rows)
        return result
    OffloadingConnectorWorker.get_finished = finished
