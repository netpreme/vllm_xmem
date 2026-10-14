# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""XMem MTier worker for CPU KV offloading.

Hosts the CPU tier in xmem MTier remote memory (allocated via
``xmem.allocate``) while reusing the native CPU offloading transfer engine
(``SingleDirectionOffloadingHandler`` + driver batch copies over raw
pointers). Upstream CPU code is untouched: this module only adapts the
buffer-provisioning side and wraps ``XMemTensorMTier`` handles so they
satisfy the tensor-like surface the native handlers assume.
"""

import torch

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (
    CanonicalKVCaches,
    GPULoadStoreSpec,
    LoadStoreSpec,
    TransferResult,
)
from vllm.v1.kv_offload.cpu.gpu_worker import SingleDirectionOffloadingHandler

logger = init_logger(__name__)


class MTierTensorView:
    """Thin adapter exposing an ``XMemTensorMTier`` as a 2D int8 tensorLike.

    The native ``SingleDirectionOffloadingHandler`` assumes the CPU buffer is
    a ``torch.Tensor`` and reaches for ``dtype``, ``ndim``, ``device``,
    ``shape``, ``data_ptr()`` and ``stride(0)``. ``XMemTensorMTier`` only
    publishes ``remote_addr``, ``shape`` and ``dtype``; this adapter supplies
    the rest. Tensor methods the handlers never call (``view``,
    ``__getitem__``, etc.) are intentionally absent.

    The adapter pins the underlying ``XMemTensorMTier`` via ``_owner`` so its
    ``__del__``-driven remote ``free`` cannot fire while vLLM still holds the
    KV-offload buffer.
    """

    __slots__ = ("_xtensor", "_owner", "_shape", "_device", "_row_stride")

    def __init__(self, xtensor, owner=None) -> None:
        # xtensor: XMemTensorMTier (shape (num_chunks, page_bytes), dtype int8)
        # owner: root handle whose lifetime governs the remote allocation. For
        # a view produced by xtensor.view(...) the returned handle already
        # holds a strong ref to its parent, so owner is None; callers may pass
        # the root explicitly to pin it past the view handle's lifetime.
        self._xtensor = xtensor
        self._owner = owner
        shape = tuple(xtensor.shape)
        self._shape = shape
        self._device = torch.device("cpu")
        # Remote storage is dense row-major for our shapes; stride(0) in
        # elements (int8 → bytes) equals shape[1].
        self._row_stride = shape[1] if len(shape) >= 2 else 0

    # --- surface the handlers actually touch ---
    @property
    def dtype(self) -> torch.dtype:
        return self._xtensor.dtype

    @property
    def ndim(self) -> int:
        return len(self._shape)

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def shape(self) -> torch.Size:
        return torch.Size(self._shape)

    def data_ptr(self) -> int:
        return self._xtensor.remote_addr

    def stride(self, dim: int) -> int:
        if dim == 0:
            return self._row_stride
        return 1

    def __repr__(self) -> str:
        return (
            f"MTierTensorView(shape={self._shape}, dtype={self.dtype}, "
            f"remote_addr={self._xtensor.remote_addr:#x})"
        )


class XMemOffloadingWorker:
    """OffloadingWorker hosting its CPU tier in MTier remote memory.

    Mirrors ``CPUOffloadingWorker``'s structure and reuses upstream
    ``SingleDirectionOffloadingHandler`` for both directions, with MTier
    buffers (wrapped in ``MTierTensorView``) in place of pinned host tensors.
    The canonical/shared-mmap layout and the Triton kernel path are not used:
    ``host_memory_is_pinned=False`` keeps transfers on the driver batch copy
    path (``ops.swap_blocks_batch``), which is pointer-agnostic.
    """

    def __init__(
        self,
        kv_caches: CanonicalKVCaches,
        blocks_per_chunk: int,
        num_cpu_chunks: int,
        bank_id: int,
    ) -> None:
        import xmem

        self._bank_id = bank_id
        logger.info(
            "XMemOffloadingWorker: allocating %d MTier tensors on bank %d...",
            len(kv_caches.tensors),
            bank_id,
        )

        gpu_tensors: list[torch.Tensor] = []
        cpu_tensors: list[MTierTensorView] = []
        self._xmem_roots: list = []  # keep owning handles alive

        for kv_cache_tensor in kv_caches.tensors:
            gpu_page_size_bytes = kv_cache_tensor.page_size_bytes
            gpu_tensor = kv_cache_tensor.tensor.view(torch.int8).view(
                (-1, gpu_page_size_bytes)
            )
            cpu_page_size_bytes = gpu_page_size_bytes * blocks_per_chunk

            xtensor = xmem.allocate(
                dims=(num_cpu_chunks, cpu_page_size_bytes),
                dtype=torch.int8,
                bank_id=bank_id,
            )
            self._xmem_roots.append(xtensor)

            gpu_tensors.append(gpu_tensor)
            cpu_tensors.append(MTierTensorView(xtensor))

        # host_memory_is_pinned=False forces the driver memcpy-batch path on
        # both directions, since MTier remote addresses are not dereferenceable
        # by Triton GPU kernels.
        self._store_handler = SingleDirectionOffloadingHandler(
            gpu_tensors=gpu_tensors,
            cpu_tensors=cpu_tensors,
            blocks_per_chunk=blocks_per_chunk,
            layer_refs_per_group=kv_caches.group_data_refs,
            gpu_to_cpu=True,
            canonical_layout=False,
            host_memory_is_pinned=False,
        )
        self._load_handler = SingleDirectionOffloadingHandler(
            gpu_tensors=gpu_tensors,
            cpu_tensors=cpu_tensors,
            blocks_per_chunk=blocks_per_chunk,
            layer_refs_per_group=kv_caches.group_data_refs,
            gpu_to_cpu=False,
            canonical_layout=False,
            host_memory_is_pinned=False,
        )

    # --- OffloadingWorker protocol ---
    def submit_store(
        self, job_id: int, src_spec: GPULoadStoreSpec, dst_spec: LoadStoreSpec
    ) -> bool:
        """Async GPU -> MTier."""
        return self._store_handler.transfer_async(job_id, src_spec, dst_spec)

    def submit_load(
        self, job_id: int, src_spec: LoadStoreSpec, dst_spec: GPULoadStoreSpec
    ) -> bool:
        """Async MTier -> GPU."""
        return self._load_handler.transfer_async(job_id, src_spec, dst_spec)

    def get_finished(self) -> list[TransferResult]:
        return self._store_handler.get_finished() + self._load_handler.get_finished()

    def wait(self, job_ids: set[int]) -> None:
        self._store_handler.wait(job_ids)
        self._load_handler.wait(job_ids)

    def shutdown(self) -> None:
        try:
            self._store_handler.shutdown()
        except Exception:
            logger.exception("Failed to shut down MTier store handler")

        try:
            self._load_handler.shutdown()
        except Exception:
            logger.exception("Failed to shut down MTier load handler")
