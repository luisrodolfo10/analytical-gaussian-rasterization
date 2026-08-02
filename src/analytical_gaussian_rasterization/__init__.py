"""Public interface for analytical Gaussian rasterization."""

from importlib.metadata import version

from .rasterizer import (
    GaussianRasterizationSettings,
    GaussianRasterizer,
    rasterize_gaussians,
)

__version__ = version("analytical-gaussian-rasterization")

__all__ = [
    "GaussianRasterizationSettings",
    "GaussianRasterizer",
    "__version__",
    "rasterize_gaussians",
]
