"""Research-only replacement for the unavailable ROCm AITER sparse MLA op.

This is deliberately not called an AITER backend: it is a PyTorch sparse MLA
adapter for experiments. DeepSeek's original top-k sparse indexer is unchanged.
It accepts the exactly packed/ragged *global* KV indices used by the original op.
It does not offload KV or select tokens itself. KV bytes and M-Tier mapping are
unchanged. Use the same implementation for all three sparse offload modes.
Only enabled with MTIER_SPARSE_RESEARCH=1 by the scratch sitecustomize module.
"""
import torch


def fallback_mla_decode_fwd(
    q: torch.Tensor,
    kv_buffer: torch.Tensor,
    o: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_last_page_lens: torch.Tensor,
    max_seqlen_qo: int,
    sm_scale: float = 1.0,
    logit_cap: float = 0.0,
    q_scale: torch.Tensor | None = None,
    kv_scale: torch.Tensor | None = None,
) -> None:
    if q_scale is not None or kv_scale is not None:
        raise NotImplementedError("Research MLA does not implement FP8 MLA")
    if q.ndim != 3 or kv_buffer.ndim != 4:
        raise ValueError("Expected [tokens,heads,576] and [cache,1,1,576]")
    if o.shape != (q.shape[0], q.shape[1], 512):
        raise ValueError("Sparse MLA output shape must be [tokens,heads,512]")
    if not q.is_cuda or q.device != kv_buffer.device:
        raise ValueError("Sparse MLA tensors must share a CUDA-alike GPU")
    if qo_indptr[0] != 0:
        raise ValueError("qo_indptr must be zero-based")
    # This ROCm sparse adapter builds one qo_indptr entry PER QUERY TOKEN
    # (not per request); KV indices are packed independently per query token.
    # Preallocated paged buffers are sliced to this step's actual KV run
    # count (kv_indptr[-1]); unused tail indices have no causal meaning.
    if qo_indptr.numel() != q.shape[0] + 1:
        raise ValueError("ROCm sparse MLA expects per-token qo_indptr")
    if kv_indptr.numel() < 2:
        raise ValueError("kv_indptr must have at least one KV run")
    device = q.device
    query_owners = torch.bucketize(
        torch.arange(q.shape[0], device=device, dtype=qo_indptr.dtype),
        qo_indptr[1:], right=True,
    )
    packed_lengths = kv_indptr[1:] - kv_indptr[:-1]
    topk = int(packed_lengths.max().item())
    if topk < 1:
        o.zero_()
        return
    position = torch.arange(topk, device=device, dtype=qo_indptr.dtype)
    # The original AITER wrapper flattens its [blocks,1,1,576] view. All 576
    # values form keys; the first 512 are the latent value passed to projection.
    keys = kv_buffer.reshape(-1, kv_buffer.shape[-1])
    if keys.shape[1] < 576:
        raise ValueError("Expected combined latent K+PE 576-dimensional cache")
    for start in range(0, q.shape[0], 32):
        end = min(start + 32, q.shape[0])
        owners = query_owners[start:end]
        starts = kv_indptr[owners]
        ends = kv_indptr[owners + 1]
        lengths = ends - starts
        valid = position[None, :] < lengths[:, None]
        indices = starts[:, None] + position[None, :]
        indices = torch.where(valid, indices, torch.zeros_like(indices))
        indices = torch.clamp(indices, 0, kv_indices.numel() - 1)
        selected_indices = kv_indices[indices.long()].reshape(-1)
        selected = torch.index_select(keys, 0, selected_indices)
        selected = selected.view(end - start, topk, -1)
        logits = torch.einsum("bhd,btd->bht", q[start:end], selected[..., :576])
        logits = logits * sm_scale + 0.0
        if logit_cap > 0:
            logits = 0.5 * logit_cap * (logits / logit_cap).tanh()
        logits = logits.float().masked_fill(~valid[:, None, :], float("-inf"))
        attention = torch.softmax(logits, dim=-1).to(q.dtype)
        o[start:end].copy_(
            torch.einsum("bht,btd->bhd", attention, selected[..., :512])
        )


def fake_mla_decode_fwd(**kwargs) -> None:
    return None


def register_if_missing() -> bool:
    from vllm._aiter_ops import IS_AITER_FOUND
    if IS_AITER_FOUND:
        print("AITER_FOUND; sparse research fallback not registered", flush=True)
        return False
    try:
        torch._C._dispatch_has_kernel_for_dispatch_key(
            "vllm::rocm_aiter_mla_decode_fwd", "CUDA"
        )
        print("Sparse AITER operator exists; fallback not registered", flush=True)
        return False
    except RuntimeError:
        pass
    from vllm.utils.torch_utils import direct_register_custom_op
    direct_register_custom_op(
        op_name="rocm_aiter_mla_decode_fwd",
        op_func=fallback_mla_decode_fwd,
        mutates_args=["o"],
        fake_impl=fake_mla_decode_fwd,
        dispatch_key="CUDA",
    )
    print("WARNING: MTIER_SPARSE_RESEARCH=1 PyTorch sparse MLA fallback active; NOT AITER", flush=True)
    return True


if __name__ != "__main__":
    register_if_missing()
