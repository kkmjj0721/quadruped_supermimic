# Copyright (c) 2026-2027 zh
"""内容：配置 CUDA 编译数学库路径。"""

import os
from pathlib import Path


def configure_cuda_libdevice() -> None:
    """保留显式数学库配置，否则使用标准 CUDA 安装目录。"""
    if "TRITON_LIBDEVICE_PATH" not in os.environ:
        os.environ["TRITON_LIBDEVICE_PATH"] = str(Path("/usr/local/cuda/nvvm/libdevice/libdevice.10.bc").resolve())
