"""Compare fused analytical batching with repeated single-camera rendering."""

from __future__ import annotations

import argparse
import gc
import math
import struct
import zlib
from collections.abc import Callable
from pathlib import Path

import torch

from analytical_gaussian_rasterization import rasterization


def make_scene(
    points: int,
    size: int,
    visible_fraction: float,
    camera_count: int,
) -> dict[str, torch.Tensor]:
    torch.manual_seed(11)
    device = torch.device("cuda")
    batch_size = 1
    means = torch.empty(batch_size, points, 3, device=device).uniform_(-0.8, 0.8)
    means[..., 2].uniform_(2.0, 4.0)
    culled_points = int(points * (1.0 - visible_fraction))
    means[:, :culled_points, 0] += 10.0
    means.requires_grad_(True)
    quats = torch.zeros(batch_size, points, 4, device=device)
    quats[..., 0] = 1.0
    quats.requires_grad_(True)
    scales = torch.empty(batch_size, points, 3, device=device).uniform_(0.003, 0.012)
    scales.requires_grad_(True)
    opacities = torch.full((batch_size, points), 0.55, device=device, requires_grad=True)
    colors = torch.rand(batch_size, points, 3, device=device, requires_grad=True)
    viewmats = torch.eye(4, device=device).expand(batch_size, camera_count, 4, 4).clone()
    translations = (
        torch.zeros(1, device=device)
        if camera_count == 1
        else torch.linspace(-0.12, 0.12, camera_count, device=device)
    )
    viewmats[:, :, 0, 3] = translations
    focal = size * 0.8
    Ks = torch.tensor(
        [[focal, 0.0, size / 2], [0.0, focal, size / 2], [0.0, 0.0, 1.0]],
        device=device,
    ).expand(batch_size, camera_count, 3, 3).clone()
    backgrounds = torch.zeros(batch_size, camera_count, 3, device=device)
    return {
        "means": means,
        "quats": quats,
        "scales": scales,
        "opacities": opacities,
        "colors": colors,
        "viewmats": viewmats,
        "Ks": Ks,
        "backgrounds": backgrounds,
    }


def render_fused(scene: dict[str, torch.Tensor], size: int, packed: bool) -> torch.Tensor:
    color, alpha, _ = rasterization(
        scene["means"], scene["quats"], scene["scales"], scene["opacities"],
        scene["colors"], scene["viewmats"], scene["Ks"], size, size,
        backgrounds=scene["backgrounds"], packed=packed, render_mode="RGB+D",
    )
    return color.mean() + alpha.mean()


def render_repeated(scene: dict[str, torch.Tensor], size: int) -> torch.Tensor:
    losses = []
    batch_size, camera_count = scene["viewmats"].shape[:2]
    for batch_index in range(batch_size):
        for camera_index in range(camera_count):
            color, alpha, _ = rasterization(
                scene["means"][batch_index], scene["quats"][batch_index],
                scene["scales"][batch_index], scene["opacities"][batch_index],
                scene["colors"][batch_index],
                scene["viewmats"][batch_index, camera_index : camera_index + 1],
                scene["Ks"][batch_index, camera_index : camera_index + 1], size, size,
                backgrounds=scene["backgrounds"][batch_index, camera_index : camera_index + 1],
                render_mode="RGB+D",
            )
            losses.append(color.mean() + alpha.mean())
    return torch.stack(losses).mean()


def write_png(image: torch.Tensor, path: Path) -> None:
    """Write a channel-last float RGB tensor without adding image dependencies."""

    pixels = image.detach().clamp(0, 1).mul(255).to(torch.uint8).cpu().contiguous()
    height, width, channels = pixels.shape
    if channels != 3:
        raise ValueError(f"Expected three image channels, received {channels}")

    def chunk(kind: bytes, payload: bytes) -> bytes:
        checksum = zlib.crc32(payload, zlib.crc32(kind)) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", checksum)

    packed = bytes(pixels.reshape(-1).tolist())
    stride = width * channels
    scanlines = b"".join(
        b"\x00" + packed[row * stride : (row + 1) * stride]
        for row in range(height)
    )
    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(scanlines, level=9))
    png += chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


@torch.no_grad()
def save_render_montage(
    scene: dict[str, torch.Tensor],
    size: int,
    output_path: Path,
) -> None:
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


def measure(
    function: Callable[[], torch.Tensor],
    iterations: int,
    warmups: int,
) -> tuple[float, float]:
    for _ in range(warmups):
        function().backward()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(iterations):
        function().backward()
    end.record()
    torch.cuda.synchronize()
    milliseconds = start.elapsed_time(end) / iterations
    memory_mb = torch.cuda.max_memory_allocated() / (1024**2)
    return milliseconds, memory_mb


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--points", type=int, default=50_000)
    parser.add_argument("--sizes", type=int, nargs="+", default=[256, 512])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--visible-fraction", type=float, default=0.25)
    parser.add_argument(
        "--save-images",
        type=Path,
        metavar="DIRECTORY",
        help="save a fused RGB montage for every requested size and batch",
    )
    args = parser.parse_args()
    if not 0.0 <= args.visible_fraction <= 1.0:
        parser.error("--visible-fraction must be between 0 and 1")
    if any(batch_size < 1 for batch_size in args.batch_sizes):
        parser.error("--batch-sizes values must be positive")
    for size in args.sizes:
        batch_one_dense_ms = None
        for camera_count in args.batch_sizes:
            gc.collect()
            torch.cuda.empty_cache()
            scene = make_scene(args.points, size, args.visible_fraction, camera_count)
            results = {
                "dense": measure(
                    lambda: render_fused(scene, size, False),
                    args.iterations,
                    args.warmups,
                ),
                "packed": measure(
                    lambda: render_fused(scene, size, True),
                    args.iterations,
                    args.warmups,
                ),
                "repeated": measure(
                    lambda: render_repeated(scene, size),
                    args.iterations,
                    args.warmups,
                ),
            }
            print(
                f"B=1 C={camera_count} N={args.points:,} {size}x{size} "
                f"visible={args.visible_fraction:.0%}"
            )
            for name, (milliseconds, memory_mb) in results.items():
                print(
                    f"  {name:8s} {milliseconds:9.2f} ms  "
                    f"{milliseconds / camera_count:8.2f} ms/view  "
                    f"peak {memory_mb:8.1f} MiB"
                )
            speedup = results["repeated"][0] / results["dense"][0]
            print(f"  dense speedup over repeated: {speedup:.2f}x")
            if camera_count == 1:
                batch_one_dense_ms = results["dense"][0]
            elif batch_one_dense_ms is not None:
                throughput_gain = camera_count * batch_one_dense_ms / results["dense"][0]
                print(f"  dense throughput over batch 1: {throughput_gain:.2f}x")
            if args.save_images is not None:
                output_path = (
                    args.save_images
                    / f"benchmark_batch_{camera_count}_{size}.png"
                )
                save_render_montage(scene, size, output_path)
                print(f"  saved {output_path}")


if __name__ == "__main__":
    main()
