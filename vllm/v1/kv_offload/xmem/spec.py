# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""XMem offloading spec: native CPU offloading on an MTier xmem host tier.

Same scheduler-side behavior as CPUOffloadingSpec; only the worker-side
CPU buffers are allocated in xmem MTier remote memory (via xmem.allocate)
instead of pinned host memory.
"""

import os

from typing_extensions import override

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import CanonicalKVCaches, OffloadingWorker
from vllm.v1.kv_offload.config import OffloadingConfig
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec

logger = init_logger(__name__)


class XMemOffloadingSpec(CPUOffloadingSpec):
    """CPU-offloading spec whose worker-side buffers live on MTier memory."""

    def __init__(self, config: OffloadingConfig):
        super().__init__(config)
        self.bank_id: int = int(self.extra_config.get("bank_id", 0))
        self.num_banks: int = int(self.extra_config.get("num_banks", 1))
        self.blocks_per_stripe: int = int(self.extra_config.get("blocks_per_stripe", 1))
        # Client device index of server bank b is b + offset; None keeps every
        # copy on the compute GPU (the previous behaviour).
        offset = self.extra_config.get(
            "source_dma_device_offset",
            os.environ.get("VLLM_XMEM_SOURCE_DMA_DEVICE_OFFSET"),
        )
        self.source_dma_device_offset: int | None = (
            None if offset is None else int(offset)
        )
        if self.blocks_per_stripe < 1:
            raise ValueError("blocks_per_stripe must be positive")
        if self.num_banks == 1 and self.blocks_per_stripe != 1:
            raise ValueError("single-bank allocation requires one-block stripes")

    @override
    def create_worker(self, kv_caches: CanonicalKVCaches) -> OffloadingWorker:
        from vllm.v1.kv_offload.xmem import _XMEM_AVAILABLE

        if not _XMEM_AVAILABLE:
            raise RuntimeError(
                "XMemOffloadingSpec requires the 'xmem' package, which is not "
                "installed. Install it (e.g. from memory-tier-emu-framework) "
                "or unset kv_offload_mtier to use the native CPU path."
            )

        from vllm.v1.kv_offload.xmem.worker import XMemOffloadingWorker

        logger.info(
            "Creating XMemOffloadingWorker: %d chunks on MTier banks %d..%d"
            ", %d blocks/stripe",
            self.num_chunks,
            self.bank_id,
            self.bank_id + self.num_banks - 1,
            self.blocks_per_stripe,
        )
        return XMemOffloadingWorker(
            kv_caches=kv_caches,
            blocks_per_chunk=self.blocks_per_chunk,
            num_cpu_chunks=self.num_chunks,
            bank_id=self.bank_id,
            num_banks=self.num_banks,
            blocks_per_stripe=self.blocks_per_stripe,
            source_dma_device_offset=self.source_dma_device_offset,
        )

    @override
    def get_worker(self, kv_caches: CanonicalKVCaches) -> OffloadingWorker:
        # CPUOffloadingSpec.get_worker defers to create_worker and caches the
        # result; the base implementation is reused unchanged.
        return super().get_worker(kv_caches)
