"""CUDA validation for compact selected-pixel analytical rasterization."""

from __future__ import annotations

import pytest
import torch

from analytical_gaussian_rasterization import rasterization


def make_inputs() -> dict[str, torch.Tensor]:
    """Create a small differentiable multi-camera Gaussian scene."""

    torch.manual_seed(31)
    batch_count, camera_count, gaussian_count = 2, 2, 13
    means = torch.randn(batch_count, gaussian_count, 3, device="cuda") * 0.15
    means[..., 2] += 2.2
    quats = torch.zeros(batch_count, gaussian_count, 4, device="cuda")
    quats[..., 0] = 1.0
    scales = torch.full((batch_count, gaussian_count, 3), 0.065, device="cuda")
    opacities = torch.full((batch_count, gaussian_count), 0.58, device="cuda")
    colors = torch.rand(batch_count, gaussian_count, 3, device="cuda")
    viewmats = torch.eye(4, device="cuda").expand(batch_count, camera_count, 4, 4).clone()
    viewmats[:, 1, 0, 3] = 0.07
    Ks = torch.tensor(
        [[34.0, 0.0, 16.0], [0.0, 34.0, 16.0], [0.0, 0.0, 1.0]], device="cuda"
    ).expand(batch_count, camera_count, 3, 3).clone()
    backgrounds = torch.rand(batch_count, camera_count, 3, device="cuda") * 0.1
    values = {
        "means": means,
        "quats": quats,
        "scales": scales,
        "opacities": opacities,
        "colors": colors,
        "viewmats": viewmats,
        "Ks": Ks,
        "backgrounds": backgrounds,
    }
    for name in ("means", "quats", "scales", "opacities", "colors"):
        values[name] = values[name].requires_grad_(True)
    return values


def clone_inputs(values: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Clone differentiable inputs while sharing constant camera parameters."""

    copied = dict(values)
    for name in ("means", "quats", "scales", "opacities", "colors"):
        copied[name] = values[name].detach().clone().requires_grad_(True)
    return copied


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_sparse_pixels_match_dense_outputs_and_gaussian_gradients() -> None:
    """Compare compact selected pixels and their Gaussian gradients to dense rendering."""

    dense_values = make_inputs()
    sparse_values = clone_inputs(dense_values)
    pixel_indices = torch.tensor(
        [[[0, 17, 144, 255, 528, 735], [31, 48, 257, 383, 512, 1000]],
         [[15, 128, 240, 333, 640, 1023], [7, 96, 310, 511, 704, 900]]],
        device="cuda",
        dtype=torch.int64,
    )
    dense_render, dense_alpha, _ = rasterization(
        **dense_values, width=32, height=32, render_mode="RGB+D"
    )
    sparse_render, sparse_alpha, sparse_meta = rasterization(
        **sparse_values,
        width=32,
        height=32,
        render_mode="RGB+D",
        pixel_indices=pixel_indices,
    )
    assert sparse_render.shape == (2, 2, 6, 4)
    assert sparse_alpha.shape == (2, 2, 6, 1)
    dense_selected = dense_render.flatten(2, 3).gather(
        2, pixel_indices[..., None].expand(-1, -1, -1, dense_render.size(-1))
    )
    dense_alpha_selected = dense_alpha.flatten(2, 3).gather(
        2, pixel_indices[..., None]
    )
    torch.testing.assert_close(sparse_render, dense_selected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(sparse_alpha, dense_alpha_selected, rtol=1e-5, atol=1e-6)
    assert sparse_meta["sparse"] is True
    assert sparse_meta["pixel_indices"] is pixel_indices
    assert sparse_meta["gaussian_ids"].numel() < 2 * 2 * 13
    assert "depths" not in sparse_meta

    torch.manual_seed(32)
    render_grad = torch.randn_like(sparse_render)
    alpha_grad = torch.randn_like(sparse_alpha)
    dense_loss = (dense_selected * render_grad).sum() + (dense_alpha_selected * alpha_grad).sum()
    sparse_loss = (sparse_render * render_grad).sum() + (sparse_alpha * alpha_grad).sum()
    dense_loss.backward()
    sparse_loss.backward()
    for name in ("means", "quats", "scales", "opacities", "colors"):
        torch.testing.assert_close(
            sparse_values[name].grad,
            dense_values[name].grad,
            rtol=2e-4,
            atol=2e-5,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_sparse_empty_active_pairs_keep_background_and_gradients_finite() -> None:
    """Keep sparse outputs and Gaussian gradients valid when culling selects no pairs."""

    values = make_inputs()
    with torch.no_grad():
        values["means"][..., 2] = 100.0
    pixel_indices = torch.tensor([[[0, 511], [17, 1000]], [[31, 500], [128, 900]]], device="cuda")
    features, alpha, meta = rasterization(
        **values,
        width=32,
        height=32,
        far_plane=10.0,
        pixel_indices=pixel_indices,
    )
    assert meta["gaussian_ids"].numel() == 0
    torch.testing.assert_close(alpha, torch.zeros_like(alpha))
    expected_backgrounds = values["backgrounds"].unsqueeze(-2).expand_as(features)
    torch.testing.assert_close(features, expected_backgrounds)
    (features.mean() + alpha.mean()).backward()
    for name in ("means", "quats", "scales", "opacities", "colors"):
        assert values[name].grad is not None
        assert torch.isfinite(values[name].grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("pixel_id", [-1, 1024])
def test_sparse_rejects_out_of_range_pixel_ids(pixel_id: int) -> None:
    """Reject selected pixels outside the image before creating tile lookups."""

    values = make_inputs()
    pixel_indices = torch.tensor([[[pixel_id], [0]], [[0], [0]]], device="cuda")
    with pytest.raises(RuntimeError, match="out-of-range"):
        rasterization(**values, width=32, height=32, pixel_indices=pixel_indices)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_sparse_rejects_duplicate_pixel_ids() -> None:
    """Reject duplicate selected pixels within one image."""

    values = make_inputs()
    pixel_indices = torch.tensor([[[17, 17], [0, 1]], [[0, 1], [2, 3]]], device="cuda")
    with pytest.raises(RuntimeError, match="unique"):
        rasterization(**values, width=32, height=32, pixel_indices=pixel_indices)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_sparse_accepts_all_pixels_in_one_tile() -> None:
    """Allow the full 16 by 16 unique pixel capacity of an active tile."""

    values = make_inputs()
    tile_pixels = torch.arange(256, device="cuda", dtype=torch.int64).view(1, 1, 256)
    pixel_indices = tile_pixels.expand(2, 2, 256).contiguous()
    features, alpha, _ = rasterization(**values, width=32, height=32, pixel_indices=pixel_indices)
    assert features.shape == (2, 2, 256, 3)
    assert alpha.shape == (2, 2, 256, 1)
    assert torch.isfinite(features).all()
    assert torch.isfinite(alpha).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_sparse_covariance_input_gathers_active_covariances() -> None:
    """Keep direct covariance output and gradient parity on the compact path."""

    dense_values = make_inputs()
    with torch.no_grad():
        rotations = torch.diag_embed(torch.ones_like(dense_values["scales"]))
        covars = rotations @ torch.diag_embed(dense_values["scales"].square()) @ rotations.transpose(-1, -2)
    sparse_values = clone_inputs(dense_values)
    dense_covars = covars.detach().clone().requires_grad_(True)
    sparse_covars = covars.detach().clone().requires_grad_(True)
    dense_direct = {key: value for key, value in dense_values.items() if key not in {"quats", "scales"}}
    sparse_direct = {key: value for key, value in sparse_values.items() if key not in {"quats", "scales"}}
    pixel_indices = torch.tensor(
        [[[0, 17, 144], [31, 48, 257]], [[15, 128, 240], [7, 96, 310]]],
        device="cuda",
    )
    dense_render, dense_alpha, _ = rasterization(
        **dense_direct, quats=None, scales=None, covars=dense_covars, width=32, height=32
    )
    sparse_render, sparse_alpha, _ = rasterization(
        **sparse_direct, quats=None, scales=None, covars=sparse_covars,
        width=32, height=32, pixel_indices=pixel_indices,
    )
    dense_selected = dense_render.flatten(2, 3).gather(
        2, pixel_indices[..., None].expand(-1, -1, -1, dense_render.size(-1))
    )
    dense_alpha_selected = dense_alpha.flatten(2, 3).gather(2, pixel_indices[..., None])
    torch.testing.assert_close(sparse_render, dense_selected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(sparse_alpha, dense_alpha_selected, rtol=1e-5, atol=1e-6)
    dense_selected.sum().backward()
    sparse_render.sum().backward()
    torch.testing.assert_close(sparse_covars.grad, dense_covars.grad, rtol=2e-4, atol=2e-5)
