# Copyright (c) 2026-2027 zh
"""内容：配置持久编译缓存与 CUDA 编译数学库路径。"""

import os
from pathlib import Path


def configure_compile_cache() -> None:
    """跨训练目录复用当前核心方案的缓存，保留用户显式配置。"""
    root = Path(__file__).resolve().parents[1] / "logs/compile_cache/p0_core_20261204"
    for variable, directory in (("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TRITON_CACHE_DIR", "triton")):
        if variable not in os.environ:
            os.environ[variable] = str(root / directory)


def configure_cuda_libdevice() -> None:
    """保留显式数学库配置，否则使用标准 CUDA 安装目录。"""
    if "TRITON_LIBDEVICE_PATH" not in os.environ:
        os.environ["TRITON_LIBDEVICE_PATH"] = str(Path("/usr/local/cuda/nvvm/libdevice/libdevice.10.bc").resolve())
