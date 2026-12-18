"""Experiment-only ROCm platform/runtime binding; leaves global installs unchanged."""
from triton import knobs
knobs.amd.libhip_path = "/opt/rocm/lib/libamdhip64.so.7"
import vllm.platforms as p
p.resolve_current_platform_cls_qualname = (
    lambda: "vllm.platforms.rocm.RocmPlatform"
)
