# @Author: Luis Rodolfo Macias
# @Email: mjluisrodolfo@gmail.com
# @Date: 2026-08-02

"""Build the PyTorch CUDA extension; package metadata lives in pyproject.toml."""

from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

ROOT = Path(__file__).parent.resolve()
CSRC = Path("src") / "analytical_gaussian_rasterization" / "csrc"


setup(
    ext_modules=[
        CUDAExtension(
            name="analytical_gaussian_rasterization._C",
            sources=[
                str(CSRC / "cuda_rasterizer" / "rasterizer_impl.cu"),
                str(CSRC / "cuda_rasterizer" / "forward.cu"),
                str(CSRC / "cuda_rasterizer" / "backward.cu"),
                str(CSRC / "rasterize_points.cu"),
                str(CSRC / "batched_rasterize.cu"),
                str(CSRC / "bindings.cpp"),
            ],
            include_dirs=[str(ROOT / CSRC / "third_party" / "glm")],
            extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3"]},
        )
    ],
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=True)},
)
