"""CUDA integration test for fused scene and camera batching."""

from __future__ import annotations

import pytest
import torch

from analytical_gaussian_rasterization import rasterization


def _inputs() -> dict[str, torch.Tensor]:
    torch.manual_seed(7)
    device = torch.device("cuda")
    batch_size, camera_count, point_count = 2, 3, 11
    means = torch.randn(batch_size, point_count, 3, device=device) * 0.16
    means[..., 2] += 2.4
    means[1, :, 0] += 0.08
    quats = torch.zeros(batch_size, point_count, 4, device=device)
    quats[..., 0] = 1.0
    scales = torch.tensor([0.075, 0.052, 0.035], device=device).expand(
        batch_size, point_count, 3
    ).clone()
    opacities = torch.full((batch_size, point_count), 0.68, device=device)
    colors = torch.rand(batch_size, point_count, 3, device=device)
    viewmats = torch.eye(4, device=device).expand(
        batch_size, camera_count, 4, 4
    ).clone()
    viewmats[:, 1, 0, 3] = 0.08
    viewmats[:, 2, 0, 3] = -0.08
    # Exercise the empty-image path without changing the other five views.
    viewmats[1, 2, 2, 3] = -10.0
    intrinsics = torch.tensor(
        [[28.0, 0.0, 16.0], [0.0, 28.0, 16.0], [0.0, 0.0, 1.0]],
        device=device,
    ).expand(batch_size, camera_count, 3, 3).clone()
    backgrounds = torch.rand(batch_size, camera_count, 3, device=device) * 0.1
    return {
        "means": means,
        "quats": quats,
        "scales": scales,
        "opacities": opacities,
        "colors": colors,
        "viewmats": viewmats,
        "Ks": intrinsics,
        "backgrounds": backgrounds,
    }


def _differentiable_inputs() -> dict[str, torch.Tensor]:
    values = _inputs()
    for name in ("means", "quats", "scales", "opacities", "colors"):
        values[name] = values[name].detach().clone().requires_grad_(True)
    return values


def _render(values: dict[str, torch.Tensor], packed: bool):
    return rasterization(
        values["means"],
        values["quats"],
        values["scales"],
        values["opacities"],
        values["colors"],
        values["viewmats"],
        values["Ks"],
        32,
        32,
        backgrounds=values["backgrounds"],
        packed=packed,
        render_mode="RGB+D",
    )


def sh_inputs() -> dict[str, torch.Tensor]:
    """Create differentiable degree-zero SH inputs for two scenes."""

    values = _inputs()
    values["colors"] = torch.rand(2, 11, 4, 3, device="cuda") * 0.05
    for name in ("means", "quats", "scales", "opacities", "colors"):
        values[name] = values[name].detach().clone().requires_grad_(True)
    return values


def render_sh(values: dict[str, torch.Tensor], packed: bool):
    """Render degree-zero SH colors through the fused rasterizer."""

    return rasterization(
        values["means"],
        values["quats"],
        values["scales"],
        values["opacities"],
        values["colors"],
        values["viewmats"],
        values["Ks"],
        32,
        32,
        backgrounds=values["backgrounds"],
        sh_degree=0,
        packed=packed,
        render_mode="RGB+D",
    )


def isotropic_inputs(visible: bool) -> dict[str, torch.Tensor]:
    """Create differentiable isotropic inputs for four fused cameras."""

    torch.manual_seed(17)
    scene_count, camera_count, point_count = 2, 4, 8
    means = torch.zeros(scene_count, point_count, 3, device="cuda")
    means[..., 2] = 2.0 if visible else 20.0
    quats = torch.zeros(scene_count, point_count, 4, device="cuda")
    quats[..., 0] = 1.0
    scales = torch.full((scene_count, point_count, 3), 0.004, device="cuda")
    opacities = torch.full((scene_count, point_count), 0.7, device="cuda")
    colors = torch.rand(scene_count, point_count, 3, device="cuda")
    viewmats = torch.eye(4, device="cuda").expand(
        scene_count, camera_count, 4, 4
    ).clone()
    intrinsics = torch.tensor(
        [[100.0, 0.0, 16.0], [0.0, 100.0, 16.0], [0.0, 0.0, 1.0]],
        device="cuda",
    ).expand(scene_count, camera_count, 3, 3).clone()
    backgrounds = torch.rand(scene_count, camera_count, 3, device="cuda") * 0.1
    values = {
        "means": means,
        "quats": quats,
        "scales": scales,
        "opacities": opacities,
        "colors": colors,
        "viewmats": viewmats,
        "Ks": intrinsics,
        "backgrounds": backgrounds,
    }
    for name in ("means", "quats", "scales", "opacities", "colors"):
        values[name] = values[name].requires_grad_(True)
    return values


def render_isotropic(values: dict[str, torch.Tensor], packed: bool):
    """Render isotropic inputs with clipping that excludes the empty case."""

    return rasterization(
        values["means"],
        values["quats"],
        values["scales"],
        values["opacities"],
        values["colors"],
        values["viewmats"],
        values["Ks"],
        32,
        32,
        backgrounds=values["backgrounds"],
        near_plane=0.01,
        far_plane=10.0,
        packed=packed,
    )


def assert_finite_input_gradients(values: dict[str, torch.Tensor]) -> None:
    """Assert that every differentiable Gaussian input has a finite gradient."""

    for name in ("means", "quats", "scales", "opacities", "colors"):
        gradient = values[name].grad
        assert gradient is not None, f"Missing gradient for {name}"
        assert torch.isfinite(gradient).all(), f"Non-finite gradient for {name}"


@pytest.mark.parametrize("packed", [False, True])
def test_empty_isotropic_fused_render_has_finite_gradients(packed: bool) -> None:
    """Keep empty fused isotropic renders finite through backward."""

    if not torch.cuda.is_available():
        raise RuntimeError("This integration test requires CUDA.")

    values = isotropic_inputs(visible=False)
    image, alpha, meta = render_isotropic(values, packed)
    assert torch.isfinite(image).all()
    assert torch.isfinite(alpha).all()
    assert torch.count_nonzero(meta["radii"]) == 0
    if packed:
        assert meta["batch_ids"].numel() == 0
        assert meta["camera_ids"].numel() == 0
        assert meta["gaussian_ids"].numel() == 0
    (image.mean() + alpha.mean()).backward()
    assert_finite_input_gradients(values)


@pytest.mark.parametrize("packed", [False, True])
def test_visible_isotropic_fused_render_has_finite_gradients(packed: bool) -> None:
    """Preserve visible isotropic forward metadata and finite backward."""

    if not torch.cuda.is_available():
        raise RuntimeError("This integration test requires CUDA.")

    values = isotropic_inputs(visible=True)
    image, alpha, meta = render_isotropic(values, packed)
    assert torch.isfinite(image).all()
    assert torch.isfinite(alpha).all()
    assert torch.all(meta["radii"] == 1)
    (image.mean() + alpha.mean()).backward()
    assert_finite_input_gradients(values)


@pytest.mark.parametrize("packed", [False, True])
def test_degree_zero_sh_fused_batch_matches_repeated_rasterization(packed: bool) -> None:
    """Match fused degree-zero SH rendering, metadata, and gradients to a loop."""

    if not torch.cuda.is_available():
        raise RuntimeError("This integration test requires CUDA.")

    gradient_names = ("means", "quats", "scales", "opacities", "colors")
    fused_inputs = sh_inputs()
    fused_color, fused_alpha, fused_meta = render_sh(fused_inputs, packed)
    (fused_color.square().mean() + fused_alpha.square().mean()).backward()
    fused_grads = {
        name: fused_inputs[name].grad.detach().clone() for name in gradient_names
    }

    loop_inputs = sh_inputs()
    loop_colors, loop_alphas = [], []
    loop_means2d, loop_radii = [], []
    loop_batch_ids, loop_camera_ids, loop_gaussian_ids = [], [], []
    for batch_index in range(2):
        scene_colors, scene_alphas = [], []
        for camera_index in range(3):
            color, alpha, meta = rasterization(
                loop_inputs["means"][batch_index],
                loop_inputs["quats"][batch_index],
                loop_inputs["scales"][batch_index],
                loop_inputs["opacities"][batch_index],
                loop_inputs["colors"][batch_index],
                loop_inputs["viewmats"][batch_index, camera_index : camera_index + 1],
                loop_inputs["Ks"][batch_index, camera_index : camera_index + 1],
                32,
                32,
                backgrounds=loop_inputs["backgrounds"][
                    batch_index, camera_index : camera_index + 1
                ],
                sh_degree=0,
                packed=packed,
                render_mode="RGB+D",
            )
            scene_colors.append(color[0])
            scene_alphas.append(alpha[0])
            if packed:
                gaussian_ids = meta["gaussian_ids"]
                assert isinstance(gaussian_ids, torch.Tensor)
                loop_means2d.append(meta["means2d"])
                loop_radii.append(meta["radii"])
                loop_gaussian_ids.append(gaussian_ids)
                loop_batch_ids.append(torch.full_like(gaussian_ids, batch_index))
                loop_camera_ids.append(torch.full_like(gaussian_ids, camera_index))
            else:
                loop_means2d.append(meta["means2d"][0])
                loop_radii.append(meta["radii"][0])
        loop_colors.append(torch.stack(scene_colors))
        loop_alphas.append(torch.stack(scene_alphas))
    loop_color = torch.stack(loop_colors)
    loop_alpha = torch.stack(loop_alphas)
    (loop_color.square().mean() + loop_alpha.square().mean()).backward()

    torch.testing.assert_close(fused_color, loop_color, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(fused_alpha, loop_alpha, rtol=2e-5, atol=2e-6)
    if packed:
        torch.testing.assert_close(fused_meta["means2d"], torch.cat(loop_means2d))
        torch.testing.assert_close(fused_meta["radii"], torch.cat(loop_radii))
        torch.testing.assert_close(fused_meta["batch_ids"], torch.cat(loop_batch_ids))
        torch.testing.assert_close(fused_meta["camera_ids"], torch.cat(loop_camera_ids))
        torch.testing.assert_close(fused_meta["gaussian_ids"], torch.cat(loop_gaussian_ids))
    else:
        torch.testing.assert_close(
            fused_meta["means2d"], torch.stack(loop_means2d).reshape(2, 3, 11, 2)
        )
        torch.testing.assert_close(
            fused_meta["radii"], torch.stack(loop_radii).reshape(2, 3, 11)
        )
        assert fused_meta["batch_ids"] is None
        assert fused_meta["camera_ids"] is None
        assert fused_meta["gaussian_ids"] is None
    for name, fused_grad in fused_grads.items():
        loop_grad = loop_inputs[name].grad
        assert loop_grad is not None and torch.isfinite(loop_grad).all()
        gradient_atol = 5e-3 if name == "quats" else 1e-5
        torch.testing.assert_close(
            fused_grad, loop_grad, rtol=1e-3, atol=gradient_atol
        )


def test_fused_batched_rasterization_matches_single_render_loop() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("This integration test requires CUDA.")

    fused_inputs = _differentiable_inputs()
    fused_color, fused_alpha, fused_meta = _render(fused_inputs, packed=False)
    fused_loss = fused_color.square().mean() + fused_alpha.square().mean()
    fused_loss.backward()
    fused_grads = {
        name: fused_inputs[name].grad.detach().clone()
        for name in ("means", "quats", "scales", "opacities", "colors")
    }

    loop_inputs = _differentiable_inputs()
    loop_colors, loop_alphas = [], []
    for batch_index in range(2):
        scene_colors, scene_alphas = [], []
        for camera_index in range(3):
            color, alpha, _ = rasterization(
                loop_inputs["means"][batch_index],
                loop_inputs["quats"][batch_index],
                loop_inputs["scales"][batch_index],
                loop_inputs["opacities"][batch_index],
                loop_inputs["colors"][batch_index],
                loop_inputs["viewmats"][batch_index, camera_index : camera_index + 1],
                loop_inputs["Ks"][batch_index, camera_index : camera_index + 1],
                32,
                32,
                backgrounds=loop_inputs["backgrounds"][
                    batch_index, camera_index : camera_index + 1
                ],
                render_mode="RGB+D",
            )
            scene_colors.append(color[0])
            scene_alphas.append(alpha[0])
        loop_colors.append(torch.stack(scene_colors))
        loop_alphas.append(torch.stack(scene_alphas))
    loop_color = torch.stack(loop_colors)
    loop_alpha = torch.stack(loop_alphas)
    (loop_color.square().mean() + loop_alpha.square().mean()).backward()

    torch.testing.assert_close(fused_color, loop_color, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(fused_alpha, loop_alpha, rtol=2e-5, atol=2e-6)
    for name, fused_grad in fused_grads.items():
        loop_grad = loop_inputs[name].grad
        assert loop_grad is not None and torch.isfinite(loop_grad).all()
        # Pixel-gradient atomics arrive in a different order in the fused launch.
        gradient_atol = 5e-3 if name == "quats" else 1e-5
        torch.testing.assert_close(
            fused_grad, loop_grad, rtol=1e-3, atol=gradient_atol
        )

    packed_inputs = _differentiable_inputs()
    packed_color, packed_alpha, packed_meta = _render(packed_inputs, packed=True)
    (packed_color.square().mean() + packed_alpha.square().mean()).backward()
    torch.testing.assert_close(packed_color, fused_color.detach(), rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(packed_alpha, fused_alpha.detach(), rtol=2e-5, atol=2e-6)
    for name, fused_grad in fused_grads.items():
        packed_grad = packed_inputs[name].grad
        assert packed_grad is not None and torch.isfinite(packed_grad).all()
        gradient_atol = 5e-3 if name == "quats" else 1e-5
        torch.testing.assert_close(
            fused_grad, packed_grad, rtol=1e-3, atol=gradient_atol
        )
    assert fused_meta["radii"].shape == (2, 3, 11)
    assert packed_meta["radii"].ndim == 1
    assert packed_meta["batch_ids"].shape == packed_meta["radii"].shape
    assert packed_alpha[1, 2].max() == 0

    # Covariance, SH, expected-depth, and channel-chunk paths share the same
    # batch orchestration and receive a compact smoke check here.
    extra = _inputs()
    rotation_matrices = torch.eye(3, device="cuda").expand(2, 11, 3, 3)
    covars = (
        rotation_matrices
        @ torch.diag_embed(extra["scales"].square())
        @ rotation_matrices.transpose(-1, -2)
    ).detach().requires_grad_(True)
    sh = (torch.rand(2, 11, 4, 37, device="cuda") * 0.05).requires_grad_(True)
    features, alpha, meta = rasterization(
        extra["means"], None, None, extra["opacities"], sh,
        extra["viewmats"], extra["Ks"], 32, 32,
        backgrounds=torch.zeros(2, 3, 37, device="cuda"),
        covars=covars, sh_degree=1, render_mode="ED",
    )
    assert features.shape == alpha.shape == (2, 3, 32, 32, 1)
    assert meta["means2d"].shape == (2, 3, 11, 2)
    features.mean().backward()
    assert sh.grad is not None and torch.isfinite(sh.grad).all()
    assert covars.grad is not None and torch.isfinite(covars.grad).all()

    try:
        rasterization(
            extra["means"], extra["quats"], extra["scales"],
            extra["opacities"], extra["colors"], extra["viewmats"], extra["Ks"],
            32, 32, render_mode="invalid",  # type: ignore[arg-type]
        )
    except ValueError:
        pass
    else:
        raise AssertionError("invalid render_mode was accepted")
