"""Benchmark dense and sparse fused analytical rasterization workloads."""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import struct
import subprocess
import sys
import zlib
from collections.abc import Callable
from pathlib import Path

import torch

from analytical_gaussian_rasterization import rasterization
from analytical_gaussian_rasterization import _C
from analytical_gaussian_rasterization.rendering import (
    _RasterizeProjectedSparse,
    _project_active_pairs,
    _quaternion_to_matrix,
)

TILE_SIZE = 16
PIXELS_PER_ACTIVE_TILE = 16


def make_scene(points: int, size: int, visible_fraction: float, camera_count: int) -> dict[str, torch.Tensor]:
    """Create the deterministic differentiable scene shared by every mode."""

    torch.manual_seed(11)
    device = torch.device("cuda")
    means = torch.empty(1, points, 3, device=device).uniform_(-0.8, 0.8)
    means[..., 2].uniform_(2.0, 4.0)
    means[:, : int(points * (1.0 - visible_fraction)), 0] += 10.0
    means.requires_grad_(True)
    quats = torch.zeros(1, points, 4, device=device)
    quats[..., 0] = 1.0
    quats.requires_grad_(True)
    scales = torch.empty(1, points, 3, device=device).uniform_(0.003, 0.012)
    scales.requires_grad_(True)
    opacities = torch.full((1, points), 0.55, device=device, requires_grad=True)
    colors = torch.rand(1, points, 3, device=device, requires_grad=True)
    viewmats = torch.eye(4, device=device).expand(1, camera_count, 4, 4).clone()
    translations = torch.zeros(1, device=device) if camera_count == 1 else torch.linspace(-0.12, 0.12, camera_count, device=device)
    viewmats[:, :, 0, 3] = translations
    focal = size * 0.8
    Ks = torch.tensor([[focal, 0.0, size / 2], [0.0, focal, size / 2], [0.0, 0.0, 1.0]], device=device).expand(1, camera_count, 3, 3).clone()
    return {
        "means": means, "quats": quats, "scales": scales, "opacities": opacities,
        "colors": colors, "viewmats": viewmats, "Ks": Ks,
        "backgrounds": torch.zeros(1, camera_count, 3, device=device),
    }


def render_fused(scene: dict[str, torch.Tensor], size: int, packed: bool) -> torch.Tensor:
    """Render one dense or packed fused batch and return a scalar loss."""

    color, alpha, _ = rasterization(
        scene["means"], scene["quats"], scene["scales"], scene["opacities"],
        scene["colors"], scene["viewmats"], scene["Ks"], size, size,
        backgrounds=scene["backgrounds"], packed=packed, render_mode="RGB+D",
    )
    return color.mean() + alpha.mean()


def render_sparse(scene: dict[str, torch.Tensor], size: int, pixel_indices: torch.Tensor) -> torch.Tensor:
    """Render selected pixels through the compact sparse path and return a loss."""

    color, alpha, meta = rasterization(
        scene["means"], scene["quats"], scene["scales"], scene["opacities"],
        scene["colors"], scene["viewmats"], scene["Ks"], size, size,
        backgrounds=scene["backgrounds"], render_mode="RGB+D", pixel_indices=pixel_indices,
    )
    if color.shape != (*pixel_indices.shape, 4) or alpha.shape != (*pixel_indices.shape, 1):
        raise RuntimeError("sparse rasterization returned an unexpected compact output shape")
    if not meta["sparse"]:
        raise RuntimeError("sparse rasterization did not report sparse metadata")
    return color.mean() + alpha.mean()


@torch.no_grad()
def sparse_pair_stats(scene: dict[str, torch.Tensor], size: int, pixel_indices: torch.Tensor) -> int:
    """Return the compact Gaussian-camera pair count for one sparse workload."""

    _, _, meta = rasterization(
        scene["means"], scene["quats"], scene["scales"], scene["opacities"],
        scene["colors"], scene["viewmats"], scene["Ks"], size, size,
        backgrounds=scene["backgrounds"], render_mode="RGB+D", pixel_indices=pixel_indices,
    )
    gaussian_ids = meta["gaussian_ids"]
    assert isinstance(gaussian_ids, torch.Tensor)
    return gaussian_ids.numel()


def measure_stage(function: Callable[[], object], iterations: int = 5) -> tuple[float, object]:
    """Measure one CUDA stage independently and retain its final result."""

    for _ in range(2):
        function()
    torch.cuda.synchronize()
    milliseconds = 0.0
    result: object = None
    for _ in range(iterations):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        result = function()
        end.record()
        end.synchronize()
        milliseconds += start.elapsed_time(end)
    return milliseconds / iterations, result


@torch.no_grad()
def sparse_stage_times(scene: dict[str, torch.Tensor], size: int, pixel_indices: torch.Tensor) -> dict[str, float]:
    """Break sparse forward work into pixel prep, culling, projection, and compositing."""

    camera_count = scene["viewmats"].shape[1]
    flat_pixels = pixel_indices.reshape(camera_count, -1).contiguous()
    rotations = _quaternion_to_matrix(scene["quats"])
    covars = rotations @ torch.diag_embed(scene["scales"].square()) @ rotations.transpose(-1, -2)
    preprocess_ms, state = measure_stage(lambda: _C.preprocess_sparse_pixels(flat_pixels, size, size))
    pixel_order, active_tiles, pixel_ranges, dense_to_active = state
    culling_ms, pair_ids = measure_stage(lambda: _C.select_active_gaussian_pairs(
        scene["means"].detach(), covars.detach(), scene["viewmats"].detach(), scene["Ks"].detach(),
        dense_to_active, size, size, 0.01, 1e10, 0.0,
    ))
    batch_ids, camera_ids, image_ids, gaussian_ids = pair_ids
    active_means = scene["means"][batch_ids, gaussian_ids]
    active_covars = covars[batch_ids, gaussian_ids]
    active_views = scene["viewmats"].detach()[batch_ids, camera_ids]
    active_Ks = scene["Ks"].detach()[batch_ids, camera_ids]
    projection_ms, projection = measure_stage(lambda: _project_active_pairs(
        active_means, active_covars, active_views, active_Ks,
    ))
    means2d, basis, sigmas, depths, radii = projection
    colors = scene["colors"][batch_ids, gaussian_ids]
    opacities = scene["opacities"][batch_ids, gaussian_ids]
    backgrounds = scene["backgrounds"].reshape(camera_count, -1)
    compositing_ms, _ = measure_stage(lambda: _RasterizeProjectedSparse.apply(
        means2d, basis, sigmas, depths, radii, colors, opacities, image_ids, gaussian_ids,
        backgrounds, flat_pixels, pixel_order, active_tiles, pixel_ranges, dense_to_active, size, size,
    ))
    return {
        "pixel_preprocess_ms": preprocess_ms,
        "culling_ms": culling_ms,
        "active_projection_ms": projection_ms,
        "sparse_compositing_ms": compositing_ms,
    }


def render_repeated(scene: dict[str, torch.Tensor], size: int) -> torch.Tensor:
    """Render every camera in a Python loop for the existing baseline."""

    losses = []
    for camera_index in range(scene["viewmats"].shape[1]):
        color, alpha, _ = rasterization(
            scene["means"][0], scene["quats"][0], scene["scales"][0], scene["opacities"][0], scene["colors"][0],
            scene["viewmats"][0, camera_index : camera_index + 1], scene["Ks"][0, camera_index : camera_index + 1], size, size,
            backgrounds=scene["backgrounds"][0, camera_index : camera_index + 1], render_mode="RGB+D",
        )
        losses.append(color.mean() + alpha.mean())
    return torch.stack(losses).mean()


def make_tile_aware_indices(size: int, camera_count: int, tile_budget: float) -> torch.Tensor:
    """Select a deterministic 4x4 patch inside each requested active image tile."""

    tile_width = size // TILE_SIZE
    active_count = max(1, math.ceil(tile_width * tile_width * tile_budget))
    active_tiles = torch.randperm(tile_width * tile_width, generator=torch.Generator().manual_seed(101))[:active_count].sort().values
    patch_axis = torch.arange(6, 10, dtype=torch.int64)
    patch_y, patch_x = torch.meshgrid(patch_axis, patch_axis, indexing="ij")
    tile_y = active_tiles.div(tile_width, rounding_mode="floor")[:, None, None]
    tile_x = active_tiles.remainder(tile_width)[:, None, None]
    pixel_ids = ((tile_y * TILE_SIZE + patch_y) * size + tile_x * TILE_SIZE + patch_x).reshape(-1)
    return pixel_ids.cuda().reshape(1, 1, -1).expand(1, camera_count, -1).contiguous()


def make_uniform_indices(size: int, camera_count: int, pixels_per_image: int) -> torch.Tensor:
    """Select a deterministic unique uniform pixel budget for every camera."""

    pixel_ids = torch.randperm(size * size, generator=torch.Generator().manual_seed(202), dtype=torch.int64)[:pixels_per_image]
    return pixel_ids.cuda().reshape(1, 1, -1).expand(1, camera_count, -1).contiguous()


def validate_indices(pixel_indices: torch.Tensor, size: int, expected_tiles: int | None = None) -> int:
    """Validate selected-pixel bounds and uniqueness, returning active tiles per image."""

    if pixel_indices.dtype != torch.int64 or not pixel_indices.is_cuda:
        raise ValueError("benchmark pixel indices must be CUDA int64 tensors")
    if torch.any((pixel_indices < 0) | (pixel_indices >= size * size)):
        raise ValueError("benchmark pixel indices are outside the image")
    ordered = pixel_indices.sort(dim=-1).values
    if pixel_indices.shape[-1] > 1 and torch.any(ordered[..., 1:] == ordered[..., :-1]):
        raise ValueError("benchmark pixel indices must be unique per image")
    tile_width = size // TILE_SIZE
    tiles = pixel_indices.div(size, rounding_mode="floor").div(TILE_SIZE, rounding_mode="floor") * tile_width + pixel_indices.remainder(size).div(TILE_SIZE, rounding_mode="floor")
    counts = [torch.unique(image_tiles).numel() for image_tiles in tiles.reshape(-1, tiles.shape[-1])]
    if len(set(counts)) != 1:
        raise ValueError("benchmark selection must activate the same number of tiles per image")
    if expected_tiles is not None and counts[0] != expected_tiles:
        raise ValueError(f"expected {expected_tiles} active tiles, found {counts[0]}")
    return counts[0]


def clear_gradients(scene: dict[str, torch.Tensor]) -> None:
    """Discard leaf gradients so each timed pass measures one backward call."""

    for value in scene.values():
        if isinstance(value, torch.Tensor) and value.requires_grad:
            value.grad = None


def measure(function: Callable[[], torch.Tensor], scene: dict[str, torch.Tensor], iterations: int, warmups: int) -> dict[str, float]:
    """Measure CUDA forward, backward, combined time, and peak allocated memory."""

    for _ in range(warmups):
        clear_gradients(scene)
        function().backward()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    forward_ms = backward_ms = combined_ms = 0.0
    for _ in range(iterations):
        clear_gradients(scene)
        start = torch.cuda.Event(enable_timing=True)
        forward_end = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        loss = function()
        forward_end.record()
        loss.backward()
        end.record()
        end.synchronize()
        forward_ms += start.elapsed_time(forward_end)
        backward_ms += forward_end.elapsed_time(end)
        combined_ms += start.elapsed_time(end)
    return {
        "forward_ms": forward_ms / iterations,
        "backward_ms": backward_ms / iterations,
        "combined_ms": combined_ms / iterations,
        "peak_memory_mib": torch.cuda.max_memory_allocated() / (1024**2),
    }


def toolchain_info() -> dict[str, object]:
    """Collect the CUDA, PyTorch, GPU, and command details needed to reproduce a run."""

    nvcc_output = subprocess.check_output(["nvcc", "--version"], text=True)
    toolkit_match = re.search(r"release (\d+\.\d+)", nvcc_output)
    if toolkit_match is None:
        raise RuntimeError("could not determine the CUDA toolkit version from nvcc")
    gpu = subprocess.check_output([
        "nvidia-smi", "--query-gpu=name,driver_version,memory.total,pstate,clocks.current.graphics,clocks.current.memory", "--format=csv,noheader",
    ], text=True).strip()
    return {
        "command": sys.argv,
        "gpu": gpu,
        "pytorch": torch.__version__,
        "pytorch_cuda": torch.version.cuda,
        "cuda_toolkit": toolkit_match.group(1),
        "cuda_versions_match": toolkit_match.group(1) == torch.version.cuda,
    }


def write_png(image: torch.Tensor, path: Path) -> None:
    """Write a channel-last float RGB tensor without adding image dependencies."""

    pixels = image.detach().clamp(0, 1).mul(255).to(torch.uint8).cpu().contiguous()
    height, width, channels = pixels.shape
    if channels != 3:
        raise ValueError(f"Expected three image channels, received {channels}")

    def chunk(kind: bytes, payload: bytes) -> bytes:
        """Encode one PNG chunk with its CRC checksum."""

        checksum = zlib.crc32(payload, zlib.crc32(kind)) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", checksum)

    packed = bytes(pixels.reshape(-1).tolist())
    stride = width * channels
    scanlines = b"".join(b"\x00" + packed[row * stride : (row + 1) * stride] for row in range(height))
    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(scanlines, level=9))
    png += chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


@torch.no_grad()
def save_render_montage(scene: dict[str, torch.Tensor], size: int, output_path: Path) -> None:
    """Save all fused camera views as a compact square montage."""

    colors, _, _ = rasterization(
        scene["means"], scene["quats"], scene["scales"], scene["opacities"],
        scene["colors"], scene["viewmats"], scene["Ks"], size, size,
        backgrounds=scene["backgrounds"], render_mode="RGB+D",
    )
    views = colors[0, ..., :3]
    columns = math.ceil(math.sqrt(len(views)))
    rows = math.ceil(len(views) / columns)
    montage = torch.zeros(rows * size, columns * size, 3, device=views.device)
    for index, view in enumerate(views):
        row, column = divmod(index, columns)
        montage[row * size : (row + 1) * size, column * size : (column + 1) * size] = view
    write_png(montage, output_path)


def print_result(result: dict[str, object], dense_ms: float, camera_count: int) -> None:
    """Print one compact performance row with sparse work summaries when present."""

    timing = result["timing"]
    assert isinstance(timing, dict)
    work = ""
    if "selection" in result:
        work = (
            f"  pixels/image {result['pixels_per_image']:6d}"
            f"  active tiles/image {result['active_tiles_per_image']:4d}"
            f"  pairs {result['active_pairs']:6d} ({result['active_pair_percent']:.2f}%)"
            f"  prep/cull/proj/comp {result['stages']['pixel_preprocess_ms']:.2f}/"
            f"{result['stages']['culling_ms']:.2f}/{result['stages']['active_projection_ms']:.2f}/"
            f"{result['stages']['sparse_compositing_ms']:.2f} ms"
        )
    print(
        f"  {result['mode']:16s} fwd {timing['forward_ms']:8.2f} ms bwd {timing['backward_ms']:8.2f} ms"
        f" total {timing['combined_ms']:8.2f} ms ({timing['combined_ms'] / camera_count:6.2f} ms/view)"
        f" dense/s {dense_ms / timing['combined_ms']:5.2f}x peak {timing['peak_memory_mib']:7.1f} MiB{work}"
    )


def main() -> None:
    """Run the dense, packed, repeated, and sparse benchmark matrix."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--points", type=int, default=50_000)
    parser.add_argument("--sizes", type=int, nargs="+", default=[256, 512])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--include-16-views", action="store_true", help="also benchmark a C=16 view batch")
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--visible-fraction", type=float, default=0.25)
    parser.add_argument("--sparse-tile-budgets", type=float, nargs="+", default=[0.01, 0.05, 0.25, 1.0])
    parser.add_argument("--json", type=Path, metavar="PATH", help="write all results and environment metadata as JSON")
    parser.add_argument("--smoke", action="store_true", help="run the first size, camera count, and sparse budget only")
    parser.add_argument("--save-images", type=Path, metavar="DIRECTORY", help="save a fused RGB montage for every requested size and batch")
    args = parser.parse_args()
    if args.include_16_views and 16 not in args.batch_sizes:
        args.batch_sizes.append(16)
    if not torch.cuda.is_available():
        parser.error("this benchmark requires CUDA")
    if not 0.0 <= args.visible_fraction <= 1.0:
        parser.error("--visible-fraction must be between 0 and 1")
    if args.points < 1 or args.iterations < 1 or args.warmups < 0:
        parser.error("--points and --iterations must be positive, and --warmups non-negative")
    if any(size < TILE_SIZE or size % TILE_SIZE for size in args.sizes):
        parser.error(f"--sizes values must be multiples of {TILE_SIZE}")
    if any(batch_size < 1 for batch_size in args.batch_sizes):
        parser.error("--batch-sizes values must be positive")
    if any(not 0.0 < budget <= 1.0 for budget in args.sparse_tile_budgets):
        parser.error("--sparse-tile-budgets values must be in (0, 1]")
    if args.smoke:
        args.sizes, args.batch_sizes, args.sparse_tile_budgets = args.sizes[:1], args.batch_sizes[:1], args.sparse_tile_budgets[:1]

    metadata = toolchain_info()
    print(json.dumps(metadata, indent=2))
    if not metadata["cuda_versions_match"]:
        print("WARNING: nvcc and PyTorch CUDA versions differ; record this with published results.")
    all_results: list[dict[str, object]] = []
    for size in args.sizes:
        for camera_count in args.batch_sizes:
            gc.collect()
            torch.cuda.empty_cache()
            scene = make_scene(args.points, size, args.visible_fraction, camera_count)
            dense_timing = measure(lambda: render_fused(scene, size, False), scene, args.iterations, args.warmups)
            results: list[dict[str, object]] = [
                {"mode": "dense", "size": size, "camera_count": camera_count, "timing": dense_timing},
                {"mode": "packed", "size": size, "camera_count": camera_count, "timing": measure(lambda: render_fused(scene, size, True), scene, args.iterations, args.warmups)},
                {"mode": "repeated", "size": size, "camera_count": camera_count, "timing": measure(lambda: render_repeated(scene, size), scene, args.iterations, args.warmups)},
            ]
            tile_count = (size // TILE_SIZE) ** 2
            for budget in args.sparse_tile_budgets:
                tile_indices = make_tile_aware_indices(size, camera_count, budget)
                active_tiles = validate_indices(tile_indices, size, max(1, math.ceil(tile_count * budget)))
                uniform_indices = make_uniform_indices(size, camera_count, tile_indices.shape[-1])
                uniform_active_tiles = validate_indices(uniform_indices, size)
                if uniform_indices.shape != tile_indices.shape:
                    raise RuntimeError("uniform and tile-aware sparse pixel budgets differ")
                for selection, indices, selected_active_tiles in (("tile-aware", tile_indices, active_tiles), ("uniform", uniform_indices, uniform_active_tiles)):
                    active_pairs = sparse_pair_stats(scene, size, indices)
                    stages = sparse_stage_times(scene, size, indices)
                    results.append({
                        "mode": f"sparse-{selection}", "selection": selection, "size": size,
                        "camera_count": camera_count, "tile_budget": budget,
                        "pixels_per_image": indices.shape[-1], "active_tiles_per_image": selected_active_tiles,
                        "active_pairs": active_pairs,
                        "total_pairs": camera_count * args.points,
                        "active_pair_percent": 100.0 * active_pairs / (camera_count * args.points),
                        "stages": stages,
                        "timing": measure(lambda indices=indices: render_sparse(scene, size, indices), scene, args.iterations, args.warmups),
                    })
            print(f"B=1 C={camera_count} N={args.points:,} {size}x{size} visible={args.visible_fraction:.0%}")
            for result in results:
                print_result(result, dense_timing["combined_ms"], camera_count)
            all_results.extend(results)
            if args.save_images is not None:
                output_path = args.save_images / f"benchmark_batch_{camera_count}_{size}.png"
                save_render_montage(scene, size, output_path)
                print(f"  saved {output_path}")
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"environment": metadata, "arguments": vars(args), "results": all_results}, indent=2, default=str) + "\n")
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
