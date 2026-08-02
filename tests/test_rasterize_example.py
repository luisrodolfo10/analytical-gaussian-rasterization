"""Render the bundled Stanford Bunny as an analytical Gaussian point cloud.

Run with pytest or directly:

    pytest -s tests/test_rasterize_example.py
    python tests/test_rasterize_example.py

Both commands write ``tmp/bunny.png`` in the repository.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import torch

from analytical_gaussian_rasterization import (
    GaussianRasterizationSettings,
    GaussianRasterizer,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
ASSET_PATH = REPOSITORY_ROOT / "assets" / "stanford_bunny_res4.ply"
OUTPUT_PATH = REPOSITORY_ROOT / "tmp" / "bunny.png"
IMAGE_SIZE = 256


def _load_ascii_ply_vertices(path: Path) -> torch.Tensor:
    """Load only XYZ vertices from a small ASCII PLY mesh."""

    lines = path.read_text(encoding="ascii").splitlines()
    vertex_count = None
    header_end = None

    for index, line in enumerate(lines):
        if line.startswith("element vertex "):
            vertex_count = int(line.rsplit(maxsplit=1)[1])
        elif line == "end_header":
            header_end = index + 1
            break

    if vertex_count is None or header_end is None:
        raise ValueError(f"Invalid ASCII PLY header: {path}")

    vertices = [
        [float(value) for value in line.split()[:3]]
        for line in lines[header_end : header_end + vertex_count]
    ]
    if len(vertices) != vertex_count:
        raise ValueError(f"Expected {vertex_count} vertices, found {len(vertices)}")

    return torch.tensor(vertices, dtype=torch.float32)


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    checksum = zlib.crc32(kind)
    checksum = zlib.crc32(payload, checksum) & 0xFFFFFFFF
    return (
        struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", checksum)
    )


def _write_rgb_png(image: torch.Tensor, path: Path) -> None:
    """Write a `(3, H, W)` float image as PNG using only the standard library."""

    pixels = (
        image.detach()
        .clamp(0.0, 1.0)
        .mul(255)
        .to(torch.uint8)
        .permute(1, 2, 0)
        .contiguous()
        .cpu()
    )
    height, width, channels = pixels.shape
    if channels != 3:
        raise ValueError(f"Expected RGB image, received {channels} channels")

    packed = bytes(pixels.reshape(-1).tolist())
    stride = width * channels
    scanlines = b"".join(
        b"\x00" + packed[row * stride : (row + 1) * stride] for row in range(height)
    )
    png = b"\x89PNG\r\n\x1a\n"
    png += _png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    png += _png_chunk(b"IDAT", zlib.compress(scanlines, level=9))
    png += _png_chunk(b"IEND", b"")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def render_example(output_path: Path = OUTPUT_PATH) -> Path:
    """Rasterize the bundled bunny and return the generated PNG path."""

    if not torch.cuda.is_available():
        raise RuntimeError("This example requires a CUDA-enabled PyTorch environment.")

    device = torch.device("cuda")
    means3D = _load_ascii_ply_vertices(ASSET_PATH).to(device)

    # Center the scan, scale it into normalized screen space, and place it in
    # front of the identity camera. Flip Y so the bunny is upright in the PNG.
    bounds_min = means3D.amin(dim=0)
    bounds_max = means3D.amax(dim=0)
    means3D = (means3D - (bounds_min + bounds_max) * 0.5) / (
        bounds_max - bounds_min
    ).amax()
    means3D[:, 1] *= -1.0
    means3D[:, :2] *= 1.45
    means3D[:, 2] += 2.5
    means3D.requires_grad_(True)

    point_count = means3D.shape[0]
    means2D = torch.zeros_like(means3D, requires_grad=True)
    opacities = torch.full(
        (point_count, 1), 0.72, dtype=torch.float32, device=device, requires_grad=True
    )

    normalized_height = (means3D[:, 1] - means3D[:, 1].amin()) / (
        means3D[:, 1].amax() - means3D[:, 1].amin()
    )
    colors_precomp = (
        torch.stack(
            (
                0.25 + 0.55 * normalized_height,
                0.35 + 0.45 * (1.0 - normalized_height),
                torch.full_like(normalized_height, 0.85),
            ),
            dim=1,
        )
        .detach()
        .requires_grad_(True)
    )

    # Slight anisotropy avoids a degenerate covariance eigenbasis while keeping
    # each mesh vertex visually close to a round Gaussian splat.
    scales = torch.tensor(
        [0.018, 0.025, 0.018], dtype=torch.float32, device=device
    ).repeat(point_count, 1)
    scales.requires_grad_(True)
    rotations = torch.zeros(
        (point_count, 4), dtype=torch.float32, device=device, requires_grad=True
    )
    with torch.no_grad():
        rotations[:, 0] = 1.0

    settings = GaussianRasterizationSettings(
        image_height=IMAGE_SIZE,
        image_width=IMAGE_SIZE,
        tanfovx=1.0,
        tanfovy=1.0,
        bg=torch.tensor([0.025, 0.03, 0.05], dtype=torch.float32, device=device),
        scale_modifier=1.0,
        viewmatrix=torch.eye(4, dtype=torch.float32, device=device),
        projmatrix=torch.eye(4, dtype=torch.float32, device=device),
        sh_degree=0,
        campos=torch.zeros(3, dtype=torch.float32, device=device),
        prefiltered=False,
        debug=False,
    )

    color, radii, depth, alpha = GaussianRasterizer(settings)(
        means3D=means3D,
        means2D=means2D,
        opacities=opacities,
        colors_precomp=colors_precomp,
        scales=scales,
        rotations=rotations,
    )

    assert color.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert depth.shape == alpha.shape == (1, IMAGE_SIZE, IMAGE_SIZE)
    assert radii.shape == (point_count,)
    assert torch.isfinite(color).all()
    assert torch.isfinite(depth).all()
    assert torch.isfinite(alpha).all()
    assert (radii > 0).any()
    assert alpha.max() > 0

    # Exercise color, depth, and alpha gradients in the same example.
    (color.mean() + depth.mean() + alpha.mean()).backward()
    for name, tensor in {
        "means3D": means3D,
        "means2D": means2D,
        "opacities": opacities,
        "colors_precomp": colors_precomp,
        "scales": scales,
        "rotations": rotations,
    }.items():
        assert tensor.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(tensor.grad).all(), f"Non-finite gradient for {name}"

    _write_rgb_png(color, output_path)
    assert output_path.is_file() and output_path.stat().st_size > 0
    print(f"Rendered example: {output_path}")
    return output_path


def test_rasterize_stanford_bunny() -> None:
    """Pytest entry point for the visual CUDA integration test."""

    render_example()


if __name__ == "__main__":
    render_example()
