# SPDX-License-Identifier: Apache-2.0
"""Native v0.31.0 X-Mem worker with independent physical-bank striping.

Scheduling and the 128-token offload layout are unchanged. Multi-bank X-Mem
allocates independent buffers and changes only remote page addresses and DMA
queues. This module keeps the upstream CPU handler and its descriptor mapping.
"""

from dataclasses import dataclass

import numpy as np
import torch

from vllm import _custom_ops as ops
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import PIN_MEMORY
from vllm.v1.kv_offload.base import (
    CanonicalKVCaches,
    GPULoadStoreSpec,
    TransferResult,
)
from vllm.v1.kv_offload.cpu.gpu_worker import (
    SingleDirectionOffloadingHandler,
    _new_descriptor_buffers,
    warm_up_load_path,
    compute_sub_block_ptrs,
)


class MTierTensorView:
    """Minimal 2-D int8 tensor-like adapter for an M-Tier remote allocation."""

    __slots__ = (
        "_xtensor",
        "_owner",
        "_shape",
        "_device",
        "_row_stride",
        "base_ptrs",
        "num_banks",
        "blocks_per_stripe",
    )

    def __init__(
        self, xtensor, owner=None, base_ptrs=None, num_banks=1, blocks_per_stripe=1
    ):
        self._xtensor = xtensor
        self._owner = owner
        self._shape = tuple(xtensor.shape)
        self._device = torch.device("cpu")
        self._row_stride = self._shape[1] if len(self._shape) >= 2 else 0
        if base_ptrs is None:
            base_ptrs = [xtensor.remote_addr]
        self.base_ptrs = tuple(base_ptrs)
        self.num_banks = num_banks
        self.blocks_per_stripe = blocks_per_stripe
        if num_banks < 1 or len(self.base_ptrs) != num_banks:
            raise ValueError("one independent base pointer per bank is required")

    @property
    def dtype(self):
        return torch.int8

    @property
    def ndim(self):
        return len(self._shape)

    @property
    def device(self):
        return self._device

    @property
    def shape(self):
        return torch.Size(self._shape)

    def data_ptr(self):
        if self.num_banks != 1:
            raise ValueError("striped addresses require a specific bank")
        return self.base_ptrs[0]

    def stride(self, dim):
        return self._row_stride if dim == 0 else 1


def compute_striped_block_ptrs(
    block_ids,
    blocks_per_chunk,
    output,
    tensor,
    skip_count,
    bank_output=None,
):
    """Map only the remote pages to independent bank-local physical addresses."""
    if not isinstance(tensor, MTierTensorView) or tensor.num_banks == 1:
        # This includes all local GPU tensors, regardless of the direction.
        compute_sub_block_ptrs(
            block_ids,
            blocks_per_chunk,
            output,
            tensor,
            skip_count,
        )
        return
    assert 0 <= skip_count < blocks_per_chunk
    expanded = (
        block_ids[:, None] * blocks_per_chunk
        + np.arange(blocks_per_chunk, dtype=np.uint64)[None, :]
    ).ravel()
    page_ids = expanded[skip_count : skip_count + len(output)].astype(np.uint64)
    assert len(page_ids) == len(output)
    stripe_blocks = tensor.blocks_per_stripe
    assert stripe_blocks >= 1
    stripe_width = tensor.num_banks * stripe_blocks
    banks = (page_ids // stripe_blocks) % tensor.num_banks
    local_pages = (page_ids // stripe_width) * stripe_blocks + page_ids % stripe_blocks
    assert bank_output is not None
    bank_output[:] = banks
    bases = np.asarray(tensor.base_ptrs, dtype=np.uint64)
    page_bytes = tensor._row_stride // blocks_per_chunk
    output[:] = bases[banks] + local_pages * page_bytes


_PEER_ACCESS_ENABLED: set[tuple[int, int]] = set()


def _enable_peer_access(peer_device: int) -> None:
    """Let the current GPU address memory of ``peer_device`` (HIP only)."""
    import ctypes

    key = (torch.cuda.current_device(), peer_device)
    if key in _PEER_ACCESS_ENABLED:
        return
    hip = ctypes.CDLL("libamdhip64.so.7")
    status = hip.hipDeviceEnablePeerAccess(ctypes.c_int(peer_device), ctypes.c_uint(0))
    # HIP keeps the status as a sticky last error that PyTorch would raise
    # later; reading it clears it. 704 = hipErrorPeerAccessAlreadyEnabled.
    hip.hipGetLastError()
    if status not in (0, 704):
        raise RuntimeError(f"hipDeviceEnablePeerAccess({peer_device}) failed: {status}")
    _PEER_ACCESS_ENABLED.add(key)


@dataclass
class StripedTransfer:
    job_id: int
    stream: object
    start_event: torch.Event
    end_event: torch.Event
    num_bytes: int
    streams: list
    dependencies: list[torch.Event]
    descriptor_roots: list


class StripedOffloadingHandlerMTier(SingleDirectionOffloadingHandler):
    """Native direct-layout copies, partitioned by independently owned banks."""

    def __init__(
        self,
        gpu_tensors,
        cpu_tensors,
        blocks_per_chunk,
        layer_refs_per_group,
        gpu_to_cpu,
        bank_devices=None,
    ):
        self.num_banks = cpu_tensors[0].num_banks
        # Optional per-bank device indices. When given, each bank's part of a
        # load is issued on a stream of the GPU that holds that bank, so the
        # source GPU writes into the compute GPU instead of the compute GPU
        # reading from every bank. Stores are unaffected: there the compute GPU
        # already is the single source.
        if bank_devices is not None:
            assert not gpu_to_cpu and len(bank_devices) == self.num_banks
        self._bank_devices = bank_devices
        self._bank_streams: dict[int, torch.cuda.Stream] = {}
        for bank in range(self.num_banks if bank_devices is not None else 0):
            self._bank_stream(bank)
        super().__init__(
            gpu_tensors=gpu_tensors,
            cpu_tensors=cpu_tensors,
            blocks_per_chunk=blocks_per_chunk,
            layer_refs_per_group=layer_refs_per_group,
            gpu_to_cpu=gpu_to_cpu,
            canonical_layout=False,
            host_memory_is_pinned=False,
        )

    def _fill_direct_ops(
        self,
        g_idx,
        group_src,
        group_dst,
        group_size,
        src_skip_count,
        dst_skip_count,
        all_src,
        all_dst,
        all_sizes,
        op_idx,
    ):
        copied = 0
        for ref in self.layer_refs_per_group[g_idx]:
            t_idx = ref.tensor_idx
            end = op_idx + group_size
            src_tensor, dst_tensor = (self.src_tensors[t_idx], self.dst_tensors[t_idx])
            src_banks = dst_banks = None
            group_banks = self._op_banks[g_idx]
            if self.gpu_to_cpu:
                dst_banks = group_banks[op_idx:end]
            else:
                src_banks = group_banks[op_idx:end]
            compute_striped_block_ptrs(
                group_src,
                self.src_blocks_per_chunk,
                all_src[op_idx:end],
                src_tensor,
                src_skip_count,
                src_banks,
            )
            compute_striped_block_ptrs(
                group_dst,
                self.dst_blocks_per_chunk,
                all_dst[op_idx:end],
                dst_tensor,
                dst_skip_count,
                dst_banks,
            )
            all_sizes[op_idx:end] = ref.page_size_bytes
            copied += group_size * ref.page_size_bytes
            op_idx = end
        return op_idx, copied

    def _bank_stream(self, bank):
        if self._bank_devices is None:
            return torch.cuda.Stream()
        stream = self._bank_streams.get(bank)
        if stream is None:
            stream = torch.cuda.Stream(device=self._bank_devices[bank])
            self._bank_streams[bank] = stream
        return stream

    @staticmethod
    def _pinned_descriptors(count):
        return tuple(
            torch.empty(count, dtype=torch.int64, pin_memory=PIN_MEMORY)
            for _ in range(3)
        )

    def transfer_async(self, job_id, src_spec, dst_spec):
        src_blocks = src_spec.block_ids
        dst_blocks = dst_spec.block_ids
        gpu_spec = src_spec if self.gpu_to_cpu else dst_spec
        assert isinstance(gpu_spec, GPULoadStoreSpec)
        group_sizes = gpu_spec.group_sizes
        block_indices = gpu_spec.block_indices
        assert len(group_sizes) == len(self.layer_refs_per_group)
        assert len(block_indices) == len(group_sizes)
        num_copy_ops = self._estimate_max_copy_ops(group_sizes)
        roots = _new_descriptor_buffers(num_copy_ops)
        all_src, all_dst, all_sizes = [t.numpy() for t in roots]
        op_banks = [
            np.zeros(num_copy_ops, dtype=np.int64) for _ in self.layer_refs_per_group
        ]
        self._op_banks = op_banks
        src_offset = dst_offset = op_idx = num_bytes = 0
        for g_idx, (group_size, block_idx) in enumerate(
            zip(group_sizes, block_indices)
        ):
            if group_size == 0:
                continue
            src_skip = block_idx % self.src_blocks_per_chunk
            dst_skip = block_idx % self.dst_blocks_per_chunk
            src_count = cdiv(group_size + src_skip, self.src_blocks_per_chunk)
            dst_count = cdiv(group_size + dst_skip, self.dst_blocks_per_chunk)
            src_end = src_offset + src_count
            dst_end = dst_offset + dst_count
            assert src_end <= len(src_blocks) and dst_end <= len(dst_blocks)
            op_idx, copied = self._fill_direct_ops(
                g_idx,
                group_src=src_blocks[src_offset:src_end],
                group_dst=dst_blocks[dst_offset:dst_end],
                group_size=group_size,
                src_skip_count=src_skip,
                dst_skip_count=dst_skip,
                all_src=all_src,
                all_dst=all_dst,
                all_sizes=all_sizes,
                op_idx=op_idx,
            )
            num_bytes += copied
            src_offset = src_end
            dst_offset = dst_end
        assert src_offset == len(src_blocks)
        assert dst_offset == len(dst_blocks), (
            dst_offset,
            len(dst_blocks),
            group_sizes,
            block_indices,
        )

        compute_stream = torch.cuda.current_stream()
        start_event = torch.Event(enable_timing=True)
        end_event = torch.Event(enable_timing=True)
        start_event.record(compute_stream)

        streams = []
        dependencies = []
        descriptor_roots = [roots]
        for bank in range(self.num_banks):
            selected = np.fromiter(
                {
                    i
                    for banks in op_banks
                    for i in np.flatnonzero(banks[:op_idx] == bank)
                },
                dtype=np.int64,
            )
            if not len(selected):
                continue
            copies = self._pinned_descriptors(len(selected))
            descriptors = (all_src, all_dst, all_sizes)
            for target, source in zip(copies, descriptors):
                target.numpy()[:] = source[selected]
            descriptor_roots.append(copies)
            stream = self._bank_stream(bank)
            streams.append(stream)
            stream.wait_stream(compute_stream)
            if self._transfers:
                stream.wait_event(self._transfers[-1].end_event)
            # Selecting the stream also selects its device for the copy.
            with torch.cuda.stream(stream):
                ops.swap_blocks_batch(
                    *copies,
                    is_src_access_order_any=not self.gpu_to_cpu,
                )
                dependency = torch.Event(enable_timing=True)
                dependency.record(stream)
                dependencies.append(dependency)

        if streams:
            # Timing events must live on one device: with per-bank devices the
            # join stream is a compute-GPU stream that waits for every bank.
            join = streams[0] if self._bank_devices is None else torch.cuda.Stream()
            if join is not streams[0]:
                streams.insert(0, join)
            with torch.cuda.stream(join):
                for dep in dependencies:
                    join.wait_event(dep)
                end_event.record(join)
        else:
            stream = torch.cuda.Stream()
            stream.wait_stream(compute_stream)
            if self._transfers:
                stream.wait_event(self._transfers[-1].end_event)
            with torch.cuda.stream(stream):
                end_event.record(stream)
            streams.append(stream)

        self._transfers.append(
            StripedTransfer(
                job_id=job_id,
                stream=streams[0],
                start_event=start_event,
                end_event=end_event,
                num_bytes=num_bytes,
                streams=streams,
                dependencies=dependencies,
                descriptor_roots=descriptor_roots,
            )
        )
        self._transfer_events[job_id] = end_event
        return True

    def get_finished(self):
        results = []
        while self._transfers and self._transfers[0].end_event.query():
            transfer = self._transfers.popleft()
            results.append(
                TransferResult(
                    job_id=transfer.job_id,
                    success=True,
                    transfer_size=transfer.num_bytes,
                    transfer_time=(
                        transfer.start_event.elapsed_time(transfer.end_event) * 1e-3
                    ),
                )
            )
            del self._transfer_events[transfer.job_id]
        return results


class XMemOffloadingWorker:
    """Native X-Mem, with explicitly selected independent bank allocations."""

    def __init__(
        self,
        kv_caches: CanonicalKVCaches,
        blocks_per_chunk: int,
        num_cpu_chunks: int,
        bank_id: int,
        num_banks: int = 1,
        blocks_per_stripe: int = 1,
        source_dma_device_offset: int | None = None,
    ):
        if blocks_per_stripe < 1:
            raise ValueError("blocks_per_stripe must be positive")
        self.blocks_per_stripe = blocks_per_stripe
        import xmem

        num_available = xmem.mbank_count()
        if (
            bank_id < 0
            or bank_id >= num_available
            or not 1 <= num_banks <= num_available
        ):
            raise ValueError("invalid physical M-Tier bank selection")
        self._bank_id = bank_id
        compute_device = torch.cuda.current_device()
        bank_ids = [(bank_id + i) % num_available for i in range(num_banks)]
        self.num_banks = num_banks
        self._xmem_roots = []
        gpu_tensors, cpu_tensors = [], []
        for cache in kv_caches.tensors:
            page_bytes = cache.page_size_bytes
            gpu_tensors.append(cache.tensor.view(torch.int8).view((-1, page_bytes)))
            cpu_page_bytes = page_bytes * blocks_per_chunk
            if num_banks == 1:
                remote = xmem.allocate(
                    dims=(num_cpu_chunks, cpu_page_bytes),
                    dtype=torch.int8,
                    bank_id=bank_id,
                )
                self._xmem_roots.append(remote)
                cpu_tensors.append(MTierTensorView(remote))
            else:
                pages_per_bank = (
                    cdiv(
                        num_cpu_chunks * blocks_per_chunk,
                        num_banks * self.blocks_per_stripe,
                    )
                    * self.blocks_per_stripe
                )

                bank_chunks = cdiv(pages_per_bank, blocks_per_chunk)
                shape = (bank_chunks, cpu_page_bytes)

                class _View:
                    dtype = torch.int8
                    # View shape is a bank's allocated rows and bytes per row.
                    # It is not a contiguous flattened logical tensor.
                    stride = page_bytes
                    _unused = 1

                view = _View()
                view.shape = shape
                view.dtype = torch.int8
                remotes = []
                for bank in range(num_banks):
                    if source_dma_device_offset is None:
                        remotes.append(
                            xmem.allocate(
                                dims=shape,
                                dtype=torch.int8,
                                bank_id=bank_ids[bank],
                            )
                        )
                        continue
                    # M-Tier maps an allocation into the current device, so
                    # allocate each bank with its own GPU selected: only then
                    # can that GPU's engine drive the load.
                    device = bank_ids[bank] + source_dma_device_offset
                    with torch.cuda.device(device):
                        _enable_peer_access(compute_device)
                        remotes.append(
                            xmem.allocate(
                                dims=shape,
                                dtype=torch.int8,
                                bank_id=bank_ids[bank],
                                device=f"cuda:{device}",
                            )
                        )
                self._xmem_roots.extend(remotes)
                cpu_tensors.append(
                    MTierTensorView(
                        view,
                        owner=remotes,
                        base_ptrs=[r.remote_addr for r in remotes],
                        num_banks=num_banks,
                        blocks_per_stripe=blocks_per_stripe,
                    )
                )
        common = dict(
            gpu_tensors=gpu_tensors,
            cpu_tensors=cpu_tensors,
            blocks_per_chunk=blocks_per_chunk,
            layer_refs_per_group=kv_caches.group_data_refs,
        )
        if num_banks == 1:
            self._store_handler = SingleDirectionOffloadingHandler(
                **common,
                gpu_to_cpu=True,
                canonical_layout=False,
                host_memory_is_pinned=False,
            )
            self._load_handler = SingleDirectionOffloadingHandler(
                **common,
                gpu_to_cpu=False,
                canonical_layout=False,
                host_memory_is_pinned=False,
            )
        else:
            self._store_handler = StripedOffloadingHandlerMTier(
                **common,
                gpu_to_cpu=True,
            )
            self._load_handler = StripedOffloadingHandlerMTier(
                **common,
                gpu_to_cpu=False,
                bank_devices=(
                    None
                    if source_dma_device_offset is None
                    else [b + source_dma_device_offset for b in bank_ids]
                ),
            )
        # One chunk per bank, so every bank's path is exercised.
        warm_up_load_path(self, num_chunks=num_banks)

    def submit_store(self, job_id, src_spec, dst_spec):
        return self._store_handler.transfer_async(job_id, src_spec, dst_spec)

    def submit_load(self, job_id, src_spec, dst_spec):
        return self._load_handler.transfer_async(job_id, src_spec, dst_spec)

    def get_finished(self):
        return self._store_handler.get_finished() + self._load_handler.get_finished()

    def wait(self, job_ids: set[int]):
        self._store_handler.wait(job_ids)
        self._load_handler.wait(job_ids)

    def shutdown(self):
        self._store_handler.shutdown()
        self._load_handler.shutdown()
