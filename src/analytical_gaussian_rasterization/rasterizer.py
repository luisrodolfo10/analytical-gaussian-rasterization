# @Author: Luis Rodolfo Macias
# @Email: mjluisrodolfo@gmail.com
# @Date: 2026-08-02

"""PyTorch interface for the analytical CUDA rasterizer.

Copyright (C) 2023, Inria, GRAPHDECO research group.
This software is restricted to non-commercial research and evaluation use under
the terms in ``LICENSE.md``.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn

from . import _C

TensorTuple = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


def _cpu_deep_copy_tuple(values: tuple[object, ...]) -> tuple[object, ...]:
    """Clone tensor arguments to CPU for a reproducible debug snapshot."""

    return tuple(
        value.detach().cpu().clone() if isinstance(value, torch.Tensor) else value
        for value in values
    )


class GaussianRasterizationSettings(NamedTuple):
    """Camera and rendering settings consumed by :class:`GaussianRasterizer`."""

    image_height: int
    image_width: int
    tanfovx: float
    tanfovy: float
    bg: torch.Tensor
    scale_modifier: float
    viewmatrix: torch.Tensor
    projmatrix: torch.Tensor
    sh_degree: int
    campos: torch.Tensor
    prefiltered: bool
    debug: bool


class _RasterizeGaussians(torch.autograd.Function):
    """Autograd bridge for the compiled analytical rasterizer."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        means3D: torch.Tensor,
        means2D: torch.Tensor,
        sh: torch.Tensor,
        colors_precomp: torch.Tensor,
        opacities: torch.Tensor,
        scales: torch.Tensor,
        rotations: torch.Tensor,
        cov3Ds_precomp: torch.Tensor,
        raster_settings: GaussianRasterizationSettings,
    ) -> TensorTuple:
        args = (
            raster_settings.bg,
            means3D,
            colors_precomp,
            opacities,
            scales,
            rotations,
            raster_settings.scale_modifier,
            cov3Ds_precomp,
            raster_settings.viewmatrix,
            raster_settings.projmatrix,
            raster_settings.tanfovx,
            raster_settings.tanfovy,
            raster_settings.image_height,
            raster_settings.image_width,
            sh,
            raster_settings.sh_degree,
            raster_settings.campos,
            raster_settings.prefiltered,
            raster_settings.debug,
        )

        if raster_settings.debug:
            cpu_args = _cpu_deep_copy_tuple(args)
            try:
                result = _C.rasterize_gaussians(*args)
            except Exception:
                torch.save(cpu_args, "snapshot_fw.dump")
                raise
        else:
            result = _C.rasterize_gaussians(*args)

        (
            num_rendered,
            color,
            depth,
            alpha,
            radii,
            geom_buffer,
            binning_buffer,
            image_buffer,
        ) = result

        ctx.raster_settings = raster_settings
        ctx.num_rendered = num_rendered
        ctx.save_for_backward(
            colors_precomp,
            means3D,
            scales,
            rotations,
            cov3Ds_precomp,
            radii,
            sh,
            geom_buffer,
            binning_buffer,
            image_buffer,
            alpha,
        )
        return color, radii, depth, alpha

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_color: torch.Tensor,
        grad_radii: torch.Tensor | None,
        grad_depth: torch.Tensor | None,
        grad_alpha: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, ...]:
        del grad_radii  # Screen-space radii are non-differentiable metadata.

        raster_settings = ctx.raster_settings
        (
            colors_precomp,
            means3D,
            scales,
            rotations,
            cov3Ds_precomp,
            radii,
            sh,
            geom_buffer,
            binning_buffer,
            image_buffer,
            alpha,
        ) = ctx.saved_tensors

        # PyTorch normally materializes missing output gradients as zeros. Keep
        # this explicit for compatibility if that behavior is disabled upstream.
        if grad_depth is None:
            grad_depth = torch.zeros_like(alpha)
        if grad_alpha is None:
            grad_alpha = torch.zeros_like(alpha)

        args = (
            raster_settings.bg,
            means3D,
            radii,
            colors_precomp,
            scales,
            rotations,
            raster_settings.scale_modifier,
            cov3Ds_precomp,
            raster_settings.viewmatrix,
            raster_settings.projmatrix,
            raster_settings.tanfovx,
            raster_settings.tanfovy,
            grad_color,
            grad_depth,
            grad_alpha,
            sh,
            raster_settings.sh_degree,
            raster_settings.campos,
            geom_buffer,
            ctx.num_rendered,
            binning_buffer,
            image_buffer,
            alpha,
            raster_settings.debug,
        )

        if raster_settings.debug:
            cpu_args = _cpu_deep_copy_tuple(args)
            try:
                gradients = _C.rasterize_gaussians_backward(*args)
            except Exception:
                torch.save(cpu_args, "snapshot_bw.dump")
                raise
        else:
            gradients = _C.rasterize_gaussians_backward(*args)

        (
            grad_means2D,
            grad_colors_precomp,
            grad_opacities,
            grad_means3D,
            grad_cov3Ds_precomp,
            grad_sh,
            grad_scales,
            grad_rotations,
        ) = gradients

        return (
            grad_means3D,
            grad_means2D,
            grad_sh,
            grad_colors_precomp,
            grad_opacities,
            grad_scales,
            grad_rotations,
            grad_cov3Ds_precomp,
            None,
        )


rasterize_gaussians = _RasterizeGaussians.apply


class GaussianRasterizer(nn.Module):
    """Differentiably render 3D Gaussians using analytical pixel integration."""

    def __init__(self, raster_settings: GaussianRasterizationSettings) -> None:
        super().__init__()
        self.raster_settings = raster_settings

    def markVisible(self, positions: torch.Tensor) -> torch.Tensor:
        """Return a mask identifying positions inside the camera frustum."""

        with torch.no_grad():
            return _C.mark_visible(
                positions,
                self.raster_settings.viewmatrix,
                self.raster_settings.projmatrix,
            )

    def forward(
        self,
        means3D: torch.Tensor,
        means2D: torch.Tensor,
        opacities: torch.Tensor,
        shs: torch.Tensor | None = None,
        colors_precomp: torch.Tensor | None = None,
        scales: torch.Tensor | None = None,
        rotations: torch.Tensor | None = None,
        cov3D_precomp: torch.Tensor | None = None,
    ) -> TensorTuple:
        """Render color, radii, alpha-weighted view-space depth, and alpha."""

        if (shs is None) == (colors_precomp is None):
            raise ValueError("Provide exactly one of shs or colors_precomp.")

        has_scale_rotation = scales is not None and rotations is not None
        has_partial_scale_rotation = (scales is None) != (rotations is None)
        if has_partial_scale_rotation:
            raise ValueError("scales and rotations must be provided together.")
        if has_scale_rotation == (cov3D_precomp is not None):
            raise ValueError(
                "Provide exactly one of the scales/rotations pair or cov3D_precomp."
            )

        empty = means3D.new_empty(0)
        shs = empty if shs is None else shs
        colors_precomp = empty if colors_precomp is None else colors_precomp
        scales = empty if scales is None else scales
        rotations = empty if rotations is None else rotations
        cov3D_precomp = empty if cov3D_precomp is None else cov3D_precomp

        return rasterize_gaussians(
            means3D,
            means2D,
            shs,
            colors_precomp,
            opacities,
            scales,
            rotations,
            cov3D_precomp,
            self.raster_settings,
        )
