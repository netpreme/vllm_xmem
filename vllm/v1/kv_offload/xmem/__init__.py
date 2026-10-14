# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MTier (xmem) CPU KV offloading spec/worker.

Registers the "XMemOffloadingSpec" so that a native CPU-offloading deployment
can host its CPU tier on xmem MTier remote memory instead of pinned host
memory, without touching the native cpu/ subtree.
"""

try:
    import xmem  # noqa: F401

    _XMEM_AVAILABLE = True
except ImportError:
    _XMEM_AVAILABLE = False

__all__ = ["_XMEM_AVAILABLE"]
