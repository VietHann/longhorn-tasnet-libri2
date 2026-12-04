#!/usr/bin/env python3
"""Build only upstream Longhorn's online scan extension for the active GPU."""
import os
import sys
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension


def _default_arch():
    import torch
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        return f"{major}{minor}"
    return "80"


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: build_longhorn_scan.py LONGHORN_CUDA_SOURCE")
    source = Path(sys.argv[1]).resolve()
    scan = source / "csrc" / "selective_scan"
    arch_env = os.environ.get("LONGHORN_CUDA_ARCHS")
    arch_list = (arch_env if arch_env and arch_env.strip() else _default_arch()).split(";")
    gencode = [arg for arch in arch_list if arch.strip()
               for arg in ("-gencode", f"arch=compute_{arch.strip()},code=sm_{arch.strip()}")]
    os.chdir(Path(__file__).resolve().parents[1])
    sys.argv = ["setup.py", "build_ext", "--inplace"]
    setup(
        name="longhorn-online-scan-local",
        ext_modules=[CUDAExtension(
            name="online_selective_scan_cuda",
            sources=[str(scan / name) for name in (
                "online_selective_scan.cpp",
                "selective_scan_online_fwd.cu",
                "selective_scan_online_bwd.cu",
            )],
            include_dirs=[str(scan)],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": ["-O3", "-std=c++17", "--use_fast_math",
                         "--expt-relaxed-constexpr", "--expt-extended-lambda",
                         "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
                         "-U__CUDA_NO_BFLOAT16_OPERATORS__", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                         "-U__CUDA_NO_BFLOAT162_OPERATORS__", "-U__CUDA_NO_BFLOAT162_CONVERSIONS__",
                         *gencode],
            },
        )],
        cmdclass={"build_ext": BuildExtension},
    )


if __name__ == "__main__":
    main()
