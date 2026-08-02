# @Author: Luis Rodolfo Macias
# @Email: mjluisrodolfo@gmail.com
# @Date: 2026-08-02

"""Public interface for analytical Gaussian rasterization."""

from importlib.metadata import version

from .rasterizer import (
    GaussianRasterizationSettings,
    GaussianRasterizer,
    rasterize_gaussians,
)
from .rendering import rasterization

__version__ = version("analytical-gaussian-rasterization")

__all__ = [
    "GaussianRasterizationSettings",
    "GaussianRasterizer",
    "__version__",
    "rasterize_gaussians",
    "rasterization",
]
