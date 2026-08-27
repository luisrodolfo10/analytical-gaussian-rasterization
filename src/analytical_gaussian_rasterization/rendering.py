# @Author: Luis Rodolfo Macias
# @Email: mjluisrodolfo@gmail.com
# @Date: 2026-08-02

"""gsplat-style batched interface for analytical Gaussian rasterization."""

from __future__ import annotations

import math
from typing import Literal

import torch

from . import _C

RenderMode = Literal["RGB", "D", "ED", "RGB+D"]


class _RasterizeProjected(torch.autograd.Function):
    """Autograd bridge for the fused batched analytical compositor."""

    @staticmethod
    def forward(
        ctx,
        means2d: torch.Tensor,
        basis: torch.Tensor,
        sigmas: torch.Tensor,
        depths: torch.Tensor,
        radii: torch.Tensor,
        colors: torch.Tensor,
        opacities: torch.Tensor,
        image_ids: torch.Tensor,
        gaussian_ids: torch.Tensor,
        backgrounds: torch.Tensor,
        width: int,
        height: int,
    ):
        result = _C.rasterize_projected_batched(
            means2d,
            basis,
            sigmas,
            depths,
            radii,
            colors,
            opacities,
            image_ids,
            backgrounds,
            width,
            height,
        )
        color, alpha, depth, point_list, ranges, final_t, n_contrib = result
        ctx.width = width
        ctx.height = height
        ctx.save_for_backward(
            means2d,
            basis,
            sigmas,
            depths,
            colors,
            opacities,
            image_ids,
            gaussian_ids,
            backgrounds,
            point_list,
            ranges,
            final_t,
            n_contrib,
        )
        return color, alpha, depth

    @staticmethod
    def backward(ctx, grad_color, grad_alpha, grad_depth):
        (
            means2d,
            basis,
            sigmas,
            depths,
            colors,
            opacities,
            image_ids,
            gaussian_ids,
            backgrounds,
            point_list,
            ranges,
            final_t,
            n_contrib,
        ) = ctx.saved_tensors
        del gaussian_ids
        if grad_color is None:
            grad_color = torch.zeros(
                (*grad_alpha.shape[:-1], colors.shape[-1]),
                device=colors.device,
                dtype=colors.dtype,
            )
        if grad_alpha is None:
            grad_alpha = torch.zeros_like(final_t).unsqueeze(-1)
        if grad_depth is None:
            grad_depth = torch.zeros_like(final_t).unsqueeze(-1)
        grads = _C.rasterize_projected_batched_backward(
            means2d,
            basis,
            sigmas,
            depths,
            colors,
            opacities,
            image_ids,
            backgrounds,
            point_list,
            ranges,
            final_t,
            n_contrib,
            grad_color.contiguous(),
            grad_alpha.contiguous(),
            grad_depth.contiguous(),
            ctx.width,
            ctx.height,
        )
        grad_means2d, grad_basis, grad_sigmas, grad_depths, grad_colors, grad_opacities = grads
        return (
            grad_means2d,
            grad_basis,
            grad_sigmas,
            grad_depths,
            None,
            grad_colors,
            grad_opacities,
            None,
            None,
            None,
            None,
            None,
        )


class _RasterizeProjectedSparse(torch.autograd.Function):
    """Autograd bridge for compact selected-pixel analytical compositing."""

    @staticmethod
    def forward(
        ctx,
        means2d: torch.Tensor,
        basis: torch.Tensor,
        sigmas: torch.Tensor,
        depths: torch.Tensor,
        radii: torch.Tensor,
        colors: torch.Tensor,
        opacities: torch.Tensor,
        image_ids: torch.Tensor,
        gaussian_ids: torch.Tensor,
        backgrounds: torch.Tensor,
        pixel_indices: torch.Tensor,
        pixel_order: torch.Tensor,
        active_tiles: torch.Tensor,
        pixel_ranges: torch.Tensor,
        dense_to_active: torch.Tensor,
        width: int,
        height: int,
    ):
        result = _C.rasterize_projected_sparse_batched(
            means2d,
            basis,
            sigmas,
            depths,
            radii,
            colors,
            opacities,
            image_ids,
            backgrounds,
            pixel_indices,
            pixel_order,
            active_tiles,
            pixel_ranges,
            dense_to_active,
            width,
            height,
        )
        (
            color,
            alpha,
            depth,
            point_list,
            ranges,
            final_t,
            n_contrib,
            pixel_order,
            active_tiles,
            pixel_ranges,
            _dense_to_active,
        ) = result
        ctx.width = width
        ctx.height = height
        ctx.save_for_backward(
            means2d,
            basis,
            sigmas,
            depths,
            colors,
            opacities,
            image_ids,
            gaussian_ids,
            backgrounds,
            pixel_indices,
            pixel_order,
            active_tiles,
            pixel_ranges,
            point_list,
            ranges,
            final_t,
            n_contrib,
        )
        return color, alpha, depth

    @staticmethod
    def backward(ctx, grad_color, grad_alpha, grad_depth):
        (
            means2d,
            basis,
            sigmas,
            depths,
            colors,
            opacities,
            image_ids,
            gaussian_ids,
            backgrounds,
            pixel_indices,
            pixel_order,
            active_tiles,
            pixel_ranges,
            point_list,
            ranges,
            final_t,
            n_contrib,
        ) = ctx.saved_tensors
        del gaussian_ids
        if grad_color is None:
            grad_color = torch.zeros(
                (*final_t.shape, colors.shape[-1]),
                device=colors.device,
                dtype=colors.dtype,
            )
        if grad_alpha is None:
            grad_alpha = torch.zeros_like(final_t).unsqueeze(-1)
        if grad_depth is None:
            grad_depth = torch.zeros_like(final_t).unsqueeze(-1)
        grads = _C.rasterize_projected_sparse_batched_backward(
            means2d,
            basis,
            sigmas,
            depths,
            colors,
            opacities,
            image_ids,
            backgrounds,
            pixel_indices,
            pixel_order,
            active_tiles,
            pixel_ranges,
            point_list,
            ranges,
            final_t,
            n_contrib,
            grad_color.contiguous(),
            grad_alpha.contiguous(),
            grad_depth.contiguous(),
            ctx.width,
            ctx.height,
        )
        grad_means2d, grad_basis, grad_sigmas, grad_depths, grad_colors, grad_opacities = grads
        return (
            grad_means2d,
            grad_basis,
            grad_sigmas,
            grad_depths,
            None,
            grad_colors,
            grad_opacities,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def _quaternion_to_matrix(quats: torch.Tensor) -> torch.Tensor:
    """Convert wxyz quaternions to rotation matrices."""

    q = torch.nn.functional.normalize(quats, dim=-1)
    w, x, y, z = q.unbind(-1)
    two = 2.0
    return torch.stack(
        (
            1 - two * (y * y + z * z),
            two * (x * y - w * z),
            two * (x * z + w * y),
            two * (x * y + w * z),
            1 - two * (x * x + z * z),
            two * (y * z - w * x),
            two * (x * z - w * y),
            two * (y * z + w * x),
            1 - two * (x * x + y * y),
        ),
        dim=-1,
    ).reshape(*q.shape[:-1], 3, 3)


def _evaluate_sh(degree: int, coeffs: torch.Tensor, directions: torch.Tensor) -> torch.Tensor:
    """Evaluate real spherical harmonics up to degree three."""

    if degree < 0 or degree > 3:
        raise ValueError("sh_degree must be between 0 and 3")
    if coeffs.shape[-2] < (degree + 1) ** 2:
        raise ValueError("colors does not contain enough SH coefficients")
    x, y, z = directions.unbind(-1)
    result = 0.28209479177387814 * coeffs[..., 0, :]
    if degree > 0:
        result = (
            result
            - 0.4886025119029199 * y[..., None] * coeffs[..., 1, :]
            + 0.4886025119029199 * z[..., None] * coeffs[..., 2, :]
            - 0.4886025119029199 * x[..., None] * coeffs[..., 3, :]
        )
    if degree > 1:
        xx, yy, zz = x * x, y * y, z * z
        xy, yz, xz = x * y, y * z, x * z
        c2 = (1.0925484305920792, -1.0925484305920792, 0.31539156525252005,
              -1.0925484305920792, 0.5462742152960396)
        result = result + c2[0] * xy[..., None] * coeffs[..., 4, :]
        result = result + c2[1] * yz[..., None] * coeffs[..., 5, :]
        result = result + c2[2] * (2 * zz - xx - yy)[..., None] * coeffs[..., 6, :]
        result = result + c2[3] * xz[..., None] * coeffs[..., 7, :]
        result = result + c2[4] * (xx - yy)[..., None] * coeffs[..., 8, :]
    if degree > 2:
        c3 = (-0.5900435899266435, 2.890611442640554, -0.4570457994644658,
              0.3731763325901154, -0.4570457994644658, 1.445305721320277,
              -0.5900435899266435)
        result = result + c3[0] * y[..., None] * (3 * x * x - y * y)[..., None] * coeffs[..., 9, :]
        result = result + c3[1] * (x * y * z)[..., None] * coeffs[..., 10, :]
        result = result + (
            c3[2]
            * y[..., None]
            * (4 * z * z - x * x - y * y)[..., None]
            * coeffs[..., 11, :]
        )
        result = result + (
            c3[3]
            * z[..., None]
            * (2 * z * z - 3 * x * x - 3 * y * y)[..., None]
            * coeffs[..., 12, :]
        )
        result = result + (
            c3[4]
            * x[..., None]
            * (4 * z * z - x * x - y * y)[..., None]
            * coeffs[..., 13, :]
        )
        result = result + c3[5] * z[..., None] * (x * x - y * y)[..., None] * coeffs[..., 14, :]
        result = result + c3[6] * x[..., None] * (x * x - 3 * y * y)[..., None] * coeffs[..., 15, :]
    return (result + 0.5).clamp_min(0.0)


def _validate_cuda_float(name: str, tensor: torch.Tensor) -> None:
    """Require a float32 CUDA tensor on the rasterizer fast path."""

    if not tensor.is_cuda or tensor.dtype != torch.float32:
        raise ValueError(f"{name} must be a float32 CUDA tensor")


def _project_active_pairs(
    active_means: torch.Tensor,
    active_covars: torch.Tensor,
    active_views: torch.Tensor,
    active_Ks: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiably project only the compact Gaussian-camera pair list."""

    rotation = active_views[:, :3, :3]
    translation = active_views[:, :3, 3]
    means_camera = (rotation @ active_means.unsqueeze(-1)).squeeze(-1) + translation
    x, y, z = means_camera.unbind(-1)
    safe_z = torch.where(
        z.abs() >= 1e-7,
        z,
        torch.where(z < 0, -torch.full_like(z, 1e-7), torch.full_like(z, 1e-7)),
    )
    fx, fy = active_Ks[:, 0, 0], active_Ks[:, 1, 1]
    means2d = torch.stack((fx * x / safe_z + active_Ks[:, 0, 2], fy * y / safe_z + active_Ks[:, 1, 2]), dim=-1)
    zeros = torch.zeros_like(safe_z)
    jacobian = torch.stack((
        fx / safe_z, zeros, -fx * x / safe_z.square(),
        zeros, fy / safe_z, -fy * y / safe_z.square(),
    ), dim=-1).reshape(-1, 2, 3)
    covars_camera = rotation @ active_covars @ rotation.transpose(-1, -2)
    covars2d = jacobian @ covars_camera @ jacobian.transpose(-1, -2)
    cov_xx, cov_xy, cov_yy = covars2d[:, 0, 0], covars2d[:, 0, 1], covars2d[:, 1, 1]
    half_trace = 0.5 * (cov_xx + cov_yy)
    root = torch.sqrt((0.5 * (cov_xx - cov_yy)).square().add(cov_xy.square()).clamp_min(1e-20))
    lambda_max = (half_trace + root).clamp_min(1e-8)
    lambda_min = (half_trace - root).clamp_min(1e-8)
    vector_x, vector_y = cov_xy, lambda_max - cov_xx
    vector_norm_squared = vector_x.square() + vector_y.square()
    vector_norm = torch.sqrt(vector_norm_squared.clamp_min(1e-24))
    fallback_x = (cov_xx >= cov_yy).to(cov_xx.dtype)
    vector_x = torch.where(vector_norm_squared > 1e-24, vector_x / vector_norm, fallback_x)
    vector_y = torch.where(vector_norm_squared > 1e-24, vector_y / vector_norm, 1.0 - fallback_x)
    basis = torch.stack((vector_x, vector_y, -vector_y, vector_x), dim=-1)
    sigmas = torch.stack((lambda_max.sqrt(), lambda_min.sqrt()), dim=-1)
    return means2d, basis, sigmas, z, torch.ceil(3.0 * sigmas[:, 0]).to(torch.int32)


def preprocess_full_sparse_tiles(
    pixel_indices: torch.Tensor,
    tile_indices: torch.Tensor,
    width: int,
    height: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build sparse state directly for pixel blocks containing complete 16x16 tiles."""
    image_count, pixels_per_image = pixel_indices.shape
    tiles_per_image = tile_indices.shape[-1]
    pixels_per_tile = 16 * 16
    if pixels_per_image != tiles_per_image * pixels_per_tile:
        raise ValueError("tile_indices requires one consecutive 16x16 pixel block per tile")
    tile_width = (width + 15) // 16
    tile_height = (height + 15) // 16
    dense_tile_count = image_count * tile_width * tile_height
    image_offsets = (
        torch.arange(image_count, device=tile_indices.device, dtype=torch.int64)
        * tile_width
        * tile_height
    )[:, None]
    active_tiles = (tile_indices + image_offsets).reshape(-1).contiguous()
    active_count = active_tiles.numel()
    pixel_order = torch.arange(
        pixel_indices.numel(), device=pixel_indices.device, dtype=torch.int32
    )
    range_starts = torch.arange(
        active_count, device=pixel_indices.device, dtype=torch.int32
    ) * pixels_per_tile
    pixel_ranges = torch.stack((range_starts, range_starts + pixels_per_tile), dim=-1)
    dense_to_active = torch.full(
        (dense_tile_count,), -1, device=pixel_indices.device, dtype=torch.int32
    )
    dense_to_active.scatter_(
        0,
        active_tiles,
        torch.arange(active_count, device=pixel_indices.device, dtype=torch.int32),
    )
    return pixel_order, active_tiles, pixel_ranges, dense_to_active


def _rasterize_active_pairs(
    means: torch.Tensor,
    quats: torch.Tensor | None,
    scales: torch.Tensor | None,
    covars: torch.Tensor | None,
    opacities: torch.Tensor,
    colors: torch.Tensor,
    viewmats: torch.Tensor,
    intrinsics: torch.Tensor,
    backgrounds: torch.Tensor | None,
    pixel_indices: torch.Tensor,
    tile_indices: torch.Tensor | None,
    width: int,
    height: int,
    near_plane: float,
    far_plane: float,
    radius_clip: float,
    sh_degree: int | None,
    render_mode: RenderMode,
    batch_dims: torch.Size,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, object]]:
    """Cull, project, and composite only Gaussian-camera pairs touching sparse tiles."""

    b, n = means.shape[:2]
    camera_count = viewmats.shape[1]
    channels = colors.shape[-1]
    if channels < 1:
        raise ValueError("colors must contain at least one feature channel")
    if backgrounds is None:
        backgrounds_b = means.new_zeros((b, camera_count, channels))
    else:
        _validate_cuda_float("backgrounds", backgrounds)
        if backgrounds.device != means.device or backgrounds.shape != batch_dims + (camera_count, channels):
            raise ValueError("backgrounds must have shape [..., C, D]")
        backgrounds_b = backgrounds.reshape(b, camera_count, channels)
    flat_pixels = pixel_indices.reshape(b * camera_count, pixel_indices.shape[-1]).contiguous()
    if tile_indices is None:
        pixel_order, active_tiles, pixel_ranges, dense_to_active = _C.preprocess_sparse_pixels(flat_pixels, width, height)
    else:
        flat_tiles = tile_indices.reshape(b * camera_count, tile_indices.shape[-1]).contiguous()
        pixel_order, active_tiles, pixel_ranges, dense_to_active = preprocess_full_sparse_tiles(
            flat_pixels, flat_tiles, width, height
        )
    if covars is None:
        assert quats is not None and scales is not None
        with torch.no_grad():
            cull_rotations = _quaternion_to_matrix(quats.detach())
            cull_covars = (
                cull_rotations
                @ torch.diag_embed(scales.detach().square())
                @ cull_rotations.transpose(-1, -2)
            )
    else:
        cull_covars = covars.detach()
    batch_ids, camera_ids, image_ids, gaussian_ids = _C.select_active_gaussian_pairs(
        means.detach().contiguous(), cull_covars.contiguous(), viewmats.contiguous(), intrinsics.contiguous(),
        dense_to_active, width, height, near_plane, far_plane, radius_clip,
    )
    active_means = means[batch_ids, gaussian_ids]
    active_views = viewmats[batch_ids, camera_ids]
    active_Ks = intrinsics[batch_ids, camera_ids]
    if covars is None:
        active_quats = quats[batch_ids, gaussian_ids]
        active_scales = scales[batch_ids, gaussian_ids]
        active_rotations = _quaternion_to_matrix(active_quats)
        active_covars = (
            active_rotations
            @ torch.diag_embed(active_scales.square())
            @ active_rotations.transpose(-1, -2)
        )
    else:
        active_covars = covars[batch_ids, gaussian_ids]
    means2d, basis, sigmas, depths, radii = _project_active_pairs(
        active_means, active_covars, active_views, active_Ks
    )
    if sh_degree is not None:
        if colors.ndim != len(batch_dims) + 3 or colors.shape[:-2] != batch_dims + (n,):
            raise ValueError("SH colors must have shape [..., N, K, D]")
        camera_centers = -(active_views[:, :3, :3].transpose(-1, -2) @ active_views[:, :3, 3, None]).squeeze(-1)
        directions = torch.nn.functional.normalize(active_means - camera_centers, dim=-1)
        projected_colors = _evaluate_sh(sh_degree, colors.reshape(b, n, colors.shape[-2], channels)[batch_ids, gaussian_ids], directions)
    elif colors.ndim == len(batch_dims) + 2 and colors.shape[:-1] == batch_dims + (n,):
        projected_colors = colors.reshape(b, n, channels)[batch_ids, gaussian_ids]
    elif colors.ndim == len(batch_dims) + 3 and colors.shape[:-2] == batch_dims + (camera_count, n):
        projected_colors = colors.reshape(b, camera_count, n, channels)[batch_ids, camera_ids, gaussian_ids]
    else:
        raise ValueError("colors must have shape [..., N, D] or [..., C, N, D]")
    active_opacities = opacities.reshape(b, n)[batch_ids, gaussian_ids]
    rendered_chunks: list[torch.Tensor] = []
    alpha = depth = None
    for channel_start in range(0, channels, 32):
        channel_end = min(channel_start + 32, channels)
        rendered_chunk, chunk_alpha, chunk_depth = _RasterizeProjectedSparse.apply(
            means2d.contiguous(), basis.contiguous(), sigmas.contiguous(), depths.contiguous(), radii.contiguous(),
            projected_colors[:, channel_start:channel_end].contiguous(), active_opacities.contiguous(), image_ids.contiguous(),
            gaussian_ids.contiguous(), backgrounds_b.reshape(b * camera_count, channels)[:, channel_start:channel_end].contiguous(),
            flat_pixels, pixel_order, active_tiles, pixel_ranges, dense_to_active, width, height,
        )
        rendered_chunks.append(rendered_chunk)
        if alpha is None:
            alpha, depth = chunk_alpha, chunk_depth
    rendered = torch.cat(rendered_chunks, dim=-1).reshape(batch_dims + (camera_count, pixel_indices.shape[-1], channels))
    assert alpha is not None and depth is not None
    alpha = alpha.reshape(batch_dims + (camera_count, pixel_indices.shape[-1], 1))
    depth = depth.reshape(batch_dims + (camera_count, pixel_indices.shape[-1], 1))
    if render_mode == "D":
        rendered = depth
    elif render_mode == "ED":
        rendered = depth / alpha.clamp_min(1e-10)
    elif render_mode == "RGB+D":
        rendered = torch.cat((rendered, depth), dim=-1)
    return rendered, alpha, {
        "batch_ids": batch_ids,
        "camera_ids": camera_ids,
        "gaussian_ids": gaussian_ids,
        "image_ids": image_ids,
        "means2d": means2d,
        "radii": radii,
        "pixel_indices": pixel_indices,
        "sparse": True,
    }


def rasterization(
    means: torch.Tensor,
    quats: torch.Tensor | None,
    scales: torch.Tensor | None,
    opacities: torch.Tensor,
    colors: torch.Tensor,
    viewmats: torch.Tensor,
    Ks: torch.Tensor,
    width: int,
    height: int,
    *,
    backgrounds: torch.Tensor | None = None,
    near_plane: float = 0.01,
    far_plane: float = 1e10,
    radius_clip: float = 0.0,
    sh_degree: int | None = None,
    packed: bool = False,
    render_mode: RenderMode = "RGB",
    covars: torch.Tensor | None = None,
    pixel_indices: torch.Tensor | None = None,
    tile_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, object]]:
    """Render arbitrary batches of scenes and cameras in one fused pipeline.

    Leading dimensions identify independent scenes, while ``C`` in the camera
    tensors identifies viewpoints that share the corresponding scene. Supplying
    ``pixel_indices`` with shape ``[..., C, P]`` renders only those flattened
    image positions and returns compact ``[..., C, P, D]`` outputs. Supplying
    ``tile_indices`` skips pixel sorting when every consecutive 256-pixel block
    contains one complete 16x16 tile identified by the corresponding tile ID.
    """

    if render_mode not in {"RGB", "D", "ED", "RGB+D"}:
        raise ValueError("render_mode must be RGB, D, ED, or RGB+D")
    if width <= 0 or height <= 0 or near_plane < 0 or far_plane <= near_plane:
        raise ValueError("invalid image dimensions or clipping planes")
    for name, tensor in {
        "means": means, "opacities": opacities, "colors": colors,
        "viewmats": viewmats, "Ks": Ks,
    }.items():
        _validate_cuda_float(name, tensor)
        if tensor.device != means.device:
            raise ValueError(f"{name} must be on {means.device}")
    batch_dims = means.shape[:-2]
    if means.shape[-1] != 3:
        raise ValueError("means must have shape [..., N, 3]")
    n = means.shape[-2]
    if opacities.shape != batch_dims + (n,):
        raise ValueError("opacities must have shape [..., N]")
    if viewmats.shape[:-3] != batch_dims or viewmats.shape[-2:] != (4, 4):
        raise ValueError("viewmats must have shape [..., C, 4, 4]")
    camera_count = viewmats.shape[-3]
    if camera_count < 1:
        raise ValueError("at least one camera is required")
    if Ks.shape != batch_dims + (camera_count, 3, 3):
        raise ValueError("Ks must have shape [..., C, 3, 3]")
    pixels_per_camera = None
    if pixel_indices is not None:
        if (
            not pixel_indices.is_cuda
            or pixel_indices.device != means.device
            or pixel_indices.dtype != torch.int64
        ):
            raise ValueError("pixel_indices must be an int64 CUDA tensor on the means device")
        if pixel_indices.ndim != len(batch_dims) + 2:
            raise ValueError("pixel_indices must have shape [..., C, P]")
        if pixel_indices.shape[:-2] != batch_dims or pixel_indices.shape[-2] != camera_count:
            raise ValueError("pixel_indices must have shape [..., C, P]")
        pixels_per_camera = pixel_indices.shape[-1]
        flat_pixel_indices = pixel_indices.reshape(-1, pixels_per_camera)
    if tile_indices is not None:
        if pixel_indices is None:
            raise ValueError("tile_indices requires pixel_indices")
        if (
            not tile_indices.is_cuda
            or tile_indices.device != means.device
            or tile_indices.dtype != torch.int64
        ):
            raise ValueError("tile_indices must be an int64 CUDA tensor on the means device")
        if tile_indices.ndim != len(batch_dims) + 2:
            raise ValueError("tile_indices must have shape [..., C, T]")
        if tile_indices.shape[:-2] != batch_dims or tile_indices.shape[-2] != camera_count:
            raise ValueError("tile_indices must have shape [..., C, T]")
    if covars is None:
        if quats is None or scales is None:
            raise ValueError("provide quats/scales or covars")
        _validate_cuda_float("quats", quats)
        _validate_cuda_float("scales", scales)
        if quats.device != means.device or scales.device != means.device:
            raise ValueError("quats and scales must be on the means device")
        if quats.shape != batch_dims + (n, 4) or scales.shape != batch_dims + (n, 3):
            raise ValueError("quats/scales have incompatible shapes")
    else:
        _validate_cuda_float("covars", covars)
        if covars.device != means.device:
            raise ValueError("covars must be on the means device")
        if covars.shape != batch_dims + (n, 3, 3):
            raise ValueError("covars must have shape [..., N, 3, 3]")

    b = math.prod(batch_dims) if batch_dims else 1
    means_b = means.reshape(b, n, 3)
    quats_b = quats.reshape(b, n, 4) if quats is not None else None
    scales_b = scales.reshape(b, n, 3) if scales is not None else None
    covars_b = covars.reshape(b, n, 3, 3) if covars is not None else None
    # Camera parameters intentionally act as constants in this release.
    views_b = viewmats.detach().reshape(b, camera_count, 4, 4)
    intrinsics_b = Ks.detach().reshape(b, camera_count, 3, 3)
    if pixel_indices is not None:
        return _rasterize_active_pairs(
            means_b,
            quats_b,
            scales_b,
            covars_b,
            opacities.reshape(b, n),
            colors,
            views_b,
            intrinsics_b,
            backgrounds,
            pixel_indices,
            tile_indices,
            width,
            height,
            near_plane,
            far_plane,
            radius_clip,
            sh_degree,
            render_mode,
            batch_dims,
        )
    if covars_b is None:
        assert quats is not None and scales is not None
        rotations = _quaternion_to_matrix(quats)
        covars = rotations @ torch.diag_embed(scales.square()) @ rotations.transpose(-1, -2)
        covars_b = covars.reshape(b, n, 3, 3)
    rotation = views_b[..., :3, :3]
    translation = views_b[..., :3, 3]
    means_camera = torch.einsum("bcij,bnj->bcni", rotation, means_b) + translation[:, :, None, :]
    covars_camera = torch.einsum(
        "bcij,bnjk,bclk->bcnil", rotation, covars_b, rotation
    )
    x, y, z = means_camera.unbind(-1)
    safe_z = torch.where(
        z.abs() >= 1e-7,
        z,
        torch.where(z < 0, -torch.full_like(z, 1e-7), torch.full_like(z, 1e-7)),
    )
    fx = intrinsics_b[..., 0, 0, None]
    fy = intrinsics_b[..., 1, 1, None]
    cx = intrinsics_b[..., 0, 2, None]
    cy = intrinsics_b[..., 1, 2, None]
    means2d = torch.stack((fx * x / safe_z + cx, fy * y / safe_z + cy), dim=-1)
    zeros = torch.zeros_like(safe_z)
    jacobian = torch.stack(
        (fx / safe_z, zeros, -fx * x / safe_z.square(),
         zeros, fy / safe_z, -fy * y / safe_z.square()), dim=-1
    ).reshape(b, camera_count, n, 2, 3)
    covars2d = jacobian @ covars_camera @ jacobian.transpose(-1, -2)
    # Closed-form symmetric 2x2 eigendecomposition avoids a cuSolver launch
    # over B*C*N tiny matrices and remains efficient for large Gaussian sets.
    cov_xx = covars2d[..., 0, 0]
    cov_xy = covars2d[..., 0, 1]
    cov_yy = covars2d[..., 1, 1]
    half_trace = 0.5 * (cov_xx + cov_yy)
    discriminant = (0.5 * (cov_xx - cov_yy)).square() + cov_xy.square()
    # The epsilon is in covariance-squared units and only affects degenerate
    # eigenvalues below the existing 1e-8 covariance floor.
    root = torch.sqrt(discriminant.clamp_min(1e-20))
    lambda_max = (half_trace + root).clamp_min(1e-8)
    lambda_min = (half_trace - root).clamp_min(1e-8)
    vector_x = cov_xy
    vector_y = lambda_max - cov_xx
    vector_norm_squared = vector_x.square() + vector_y.square()
    # Keep the existing 1e-12 eigenvector fallback while avoiding sqrt(0).
    vector_norm = torch.sqrt(vector_norm_squared.clamp_min(1e-24))
    fallback_x = (cov_xx >= cov_yy).to(cov_xx.dtype)
    fallback_y = 1.0 - fallback_x
    has_eigenvector = vector_norm_squared > 1e-24
    vector_x = torch.where(has_eigenvector, vector_x / vector_norm, fallback_x)
    vector_y = torch.where(has_eigenvector, vector_y / vector_norm, fallback_y)
    basis = torch.stack((vector_x, vector_y, -vector_y, vector_x), dim=-1)
    sigmas = torch.stack((lambda_max.sqrt(), lambda_min.sqrt()), dim=-1)
    radii = torch.ceil(3.0 * sigmas[..., 0]).to(torch.int32)
    visible = (z > near_plane) & (z < far_plane) & (radii > radius_clip)
    visible &= means2d[..., 0] + radii >= 0
    visible &= means2d[..., 0] - radii < width
    visible &= means2d[..., 1] + radii >= 0
    visible &= means2d[..., 1] - radii < height
    radii = torch.where(visible, radii, torch.zeros_like(radii))

    if sh_degree is not None:
        if (
            colors.ndim != len(batch_dims) + 3
            or colors.shape[:-2] != batch_dims + (n,)
        ):
            raise ValueError("SH colors must have shape [..., N, K, D]")
        camera_centers = -torch.einsum(
            "bcji,bcj->bci", rotation, translation
        )
        directions = torch.nn.functional.normalize(
            means_b[:, None, :, :] - camera_centers[:, :, None, :], dim=-1
        )
        coeffs = colors.reshape(b, n, colors.shape[-2], colors.shape[-1])[:, None]
        projected_colors = _evaluate_sh(sh_degree, coeffs, directions)
        if projected_colors.shape[1] == 1 and camera_count > 1:
            projected_colors = projected_colors.expand(
                b, camera_count, n, projected_colors.shape[-1]
            )
    elif colors.ndim == len(batch_dims) + 2 and colors.shape[:-1] == batch_dims + (n,):
        projected_colors = colors.reshape(b, 1, n, colors.shape[-1]).expand(
            b, camera_count, n, colors.shape[-1]
        )
    elif (
        colors.ndim == len(batch_dims) + 3
        and colors.shape[:-2] == batch_dims + (camera_count,)
        and colors.shape[-2] == n
    ):
        projected_colors = colors.reshape(b, camera_count, n, colors.shape[-1])
    else:
        raise ValueError("colors must have shape [..., N, D] or [..., C, N, D]")
    channels = projected_colors.shape[-1]
    if channels < 1:
        raise ValueError("colors must contain at least one feature channel")
    if backgrounds is None:
        backgrounds_b = means.new_zeros((b, camera_count, channels))
    else:
        _validate_cuda_float("backgrounds", backgrounds)
        if backgrounds.device != means.device:
            raise ValueError("backgrounds must be on the means device")
        if backgrounds.shape != batch_dims + (camera_count, channels):
            raise ValueError("backgrounds must have shape [..., C, D]")
        backgrounds_b = backgrounds.reshape(b, camera_count, channels)

    image_count = b * camera_count
    dense_image_ids = torch.arange(
        image_count, device=means.device, dtype=torch.int64
    )[:, None].expand(image_count, n)
    dense_gaussian_ids = torch.arange(
        n, device=means.device, dtype=torch.int64
    )[None].expand(image_count, n)
    flat_visible = visible.reshape(-1)
    if packed:
        selected = flat_visible.nonzero(as_tuple=False).squeeze(-1)
    else:
        selected = torch.arange(image_count * n, device=means.device)
    def select(value: torch.Tensor) -> torch.Tensor:
        return value.reshape(image_count * n, *value.shape[3:]).index_select(0, selected)

    selected_means = select(means2d)
    selected_basis = select(basis)
    selected_sigmas = select(sigmas)
    selected_depths = z.reshape(-1).index_select(0, selected)
    selected_radii = radii.reshape(-1).index_select(0, selected)
    selected_colors = select(projected_colors)
    selected_opacities = (
        opacities.reshape(b, 1, n)
        .expand(b, camera_count, n)
        .reshape(-1)
        .index_select(0, selected)
    )
    image_ids = dense_image_ids.reshape(-1).index_select(0, selected)
    gaussian_ids = dense_gaussian_ids.reshape(-1).index_select(0, selected)
    rendered_chunks = []
    alpha = depth = None
    # The CUDA tile kernel keeps up to 32 channels in registers/shared memory.
    # Larger feature vectors reuse the same fused image batch in channel chunks.
    for channel_start in range(0, channels, 32):
        channel_end = min(channel_start + 32, channels)
        rasterize = _RasterizeProjectedSparse if pixel_indices is not None else _RasterizeProjected
        rasterize_args = (
            selected_means.contiguous(), selected_basis.contiguous(), selected_sigmas.contiguous(),
            selected_depths.contiguous(), selected_radii.contiguous(),
            selected_colors[:, channel_start:channel_end].contiguous(),
            selected_opacities.contiguous(), image_ids.contiguous(), gaussian_ids.contiguous(),
            backgrounds_b.reshape(image_count, channels)[:, channel_start:channel_end].contiguous(),
        )
        if pixel_indices is not None:
            rendered_chunk, chunk_alpha, chunk_depth = rasterize.apply(
                *rasterize_args, flat_pixel_indices.contiguous(), width, height
            )
        else:
            rendered_chunk, chunk_alpha, chunk_depth = rasterize.apply(
                *rasterize_args, width, height
            )
        rendered_chunks.append(rendered_chunk)
        if alpha is None:
            alpha, depth = chunk_alpha, chunk_depth
    rendered = torch.cat(rendered_chunks, dim=-1)
    assert alpha is not None and depth is not None
    if pixel_indices is None:
        rendered = rendered.reshape(batch_dims + (camera_count, height, width, channels))
        alpha = alpha.reshape(batch_dims + (camera_count, height, width, 1))
        depth = depth.reshape(batch_dims + (camera_count, height, width, 1))
    else:
        assert pixels_per_camera is not None
        rendered = rendered.reshape(batch_dims + (camera_count, pixels_per_camera, channels))
        alpha = alpha.reshape(batch_dims + (camera_count, pixels_per_camera, 1))
        depth = depth.reshape(batch_dims + (camera_count, pixels_per_camera, 1))
    if render_mode == "D":
        rendered = depth
    elif render_mode == "ED":
        rendered = depth / alpha.clamp_min(1e-10)
    elif render_mode == "RGB+D":
        rendered = torch.cat((rendered, depth), dim=-1)
    meta: dict[str, object] = {
        "batch_ids": image_ids.div(camera_count, rounding_mode="floor") if packed else None,
        "camera_ids": image_ids.remainder(camera_count) if packed else None,
        "gaussian_ids": gaussian_ids if packed else None,
        "radii": selected_radii if packed else radii.reshape(batch_dims + (camera_count, n)),
        "means2d": selected_means if packed else means2d.reshape(batch_dims + (camera_count, n, 2)),
        "depths": selected_depths if packed else z.reshape(batch_dims + (camera_count, n)),
        "packed": packed,
        "n_batches": b,
        "n_cameras": camera_count,
    }
    return rendered, alpha, meta
