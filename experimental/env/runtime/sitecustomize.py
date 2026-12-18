# Initialize AMD SMI using the same system ROCm runtime as the M-Tier SDK.
import sys

sys.path.insert(0, '/opt/rocm/share/amd_smi')
import amdsmi

amdsmi.amdsmi_init()

import os
if os.getenv("MTIER_DIAG_DIR") and os.name == "posix":
    import mtier_stats_observer
    mtier_stats_observer.install()

if os.getenv("MTIER_SPARSE_RESEARCH") == "1":
    import sparse_torch_mla_fallback
