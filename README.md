# Analytical Gaussian Rasterization

A differentiable PyTorch/CUDA rasterizer for 3D Gaussians that analytically
integrates each projected Gaussian over the pixel footprint. In addition to RGB
color and screen-space radii, it returns alpha-weighted view-space depth and an
alpha image, with gradients for color, depth, and alpha losses. And also adapted a
gsplat inspired batched rasterization.

The package is distributed as `analytical-gaussian-rasterization` and imported
as `analytical_gaussian_rasterization`. It is intentionally distinct from
`diff-gaussian-rasterization`, so both implementations can be installed in the
same environment.

> **License:** this code inherits the Inria/MPII Gaussian Splatting license and
> is restricted to non-commercial research and evaluation. Read
> [LICENSE.md](LICENSE.md) before using or redistributing it.

## Release notes

### v0.2.2

- Fix non-finite backward gradients for empty renders and isotropic projected
  Gaussians in the fused rasterizer.

## Requirements

- Linux
- Python 3.9 or newer
- An NVIDIA GPU and CUDA toolkit with `nvcc`
- A CUDA-enabled PyTorch installation compatible with the local CUDA toolkit
- A C++ compiler supported by the installed PyTorch version

Installation compiles a native extension against the active PyTorch/CUDA stack.
There is no CPU fallback and no just-in-time compilation during import.

## Installation

### Install release v0.2.2

Pin the rasterizer to the `v0.2.2` Git tag in a consuming project's
`pyproject.toml`:

```toml
[project]
dependencies = [
  "torch>=2.0",
  "analytical-gaussian-rasterization @ git+https://github.com/luisrodolfo10/analytical-gaussian-rasterization.git@v0.2.2",
]
```

Then install the consuming project:

```bash
python -m pip install .
```

The project supports standard PEP 517 isolated builds. If PyTorch is already
installed and you want to guarantee that the extension builds against that exact
installation, install the build tools first and disable build isolation:

```bash
python -m pip install setuptools wheel ninja torch
python -m pip install --no-build-isolation .
```

### uv projects

Users using `uv` can mirror the build configuration used for other PyTorch
CUDA extensions:

```toml
[tool.uv]
no-build-isolation-package = ["analytical-gaussian-rasterization"]

[tool.uv.extra-build-dependencies]
analytical-gaussian-rasterization = [
  "setuptools>=77",
  "wheel>=0.45",
  "ninja>=1.11",
  "torch==2.10.*",
]

[[tool.uv.dependency-metadata]]
name = "analytical-gaussian-rasterization"
version = "0.2.2"
requires-dist = ["torch"]
```

Match the Torch constraint and CUDA index to the specific project.

### Build configuration

PyTorch discovers the CUDA toolkit automatically in most environments. Set
`CUDA_HOME` if it is installed in a non-standard location:

```bash
CUDA_HOME=/usr/local/cuda python -m pip install --no-build-isolation .
```

Use `TORCH_CUDA_ARCH_LIST` to control compiled GPU architectures and `MAX_JOBS`
to limit Ninja parallelism:

```bash
TORCH_CUDA_ARCH_LIST="8.6" MAX_JOBS=4 python -m pip install --no-build-isolation .
```

## Python API

### Fused scene and camera batches

The gsplat-style entry point accepts arbitrary leading scene dimensions and a
camera dimension. All scene/camera pairs are projected together and composited
through one image-aware CUDA sort and tile launch; it does not loop over views:

```python
from analytical_gaussian_rasterization import rasterization

features, alpha, meta = rasterization(
    means=means,          # [..., N, 3]
    quats=quats,          # [..., N, 4], wxyz
    scales=scales,        # [..., N, 3]
    opacities=opacities,  # [..., N]
    colors=colors,        # [..., N, D] or [..., C, N, D]
    viewmats=viewmats,    # [..., C, 4, 4], world-to-camera
    Ks=intrinsics,        # [..., C, 3, 3], pixel coordinates
    width=width,
    height=height,
    backgrounds=backgrounds,  # [..., C, D]
    packed=False,
    render_mode="RGB+D",
)
```

The image outputs use channels-last layout: `[..., C, H, W, D]` for features
and `[..., C, H, W, 1]` for alpha. Supported modes are `RGB`, accumulated depth
`D`, expected depth `ED`, and `RGB+D`. Set `sh_degree` for SH coefficients with
shape `[..., N, K, D]`, or pass `covars=[..., N, 3, 3]` instead of quaternions
and scales. Feature counts above 32 are processed in channel chunks.

Dense mode is the fastest default. `packed=True` compacts invisible
image/Gaussian pairs before tile intersection and exposes packed `batch_ids`,
`camera_ids`, `gaussian_ids`, radii, and projected means in `meta`.

### Sparse selected-pixel rendering

Pass `pixel_indices` to render only a fixed set of flattened pixel positions
per camera. A position is `pixel_id = y * width + x`; indices must be unique
within each image. Sparse mode returns no dense image: features have shape
`[..., C, P, D]` and alpha has shape `[..., C, P, 1]`, where `P` is the number
of requested pixels per camera.

```python
pixel_indices = torch.tensor(
    [[[0, 17, 144], [31, 48, 257]]], device="cuda", dtype=torch.int64
)  # [B, C, P]

features, alpha, meta = rasterization(
    means, quats, scales, opacities, colors, viewmats, intrinsics, width, height,
    pixel_indices=pixel_indices,
    render_mode="RGB+D",
)
# features: [B, C, P, 4] for RGB+D; alpha: [B, C, P, 1]
```

Sparse mode uses the same analytical CDF integration and front-to-back
compositing equations as dense mode. It is **not** a reduced-quality image
renderer: each returned entry is the dense rasterizer's value at that exact
pixel. Pixels not present in `pixel_indices` are intentionally absent rather
than rendered as black or approximated.

```mermaid
flowchart LR
    P[pixel_indices] --> T[CUDA pixel sort\nand active tile lookup]
    M[means, quaternions/scales\nor covariance, cameras] --> C[Detached CUDA culling]
    T --> C
    C --> Q[compact active pair IDs\nQ Gaussian-camera pairs]
    Q --> G[Build covariance and project\ndifferentiably only Q pairs]
    T --> R[Active-tile compositor]
    G --> R
    R --> O[compact selected-pixel outputs\nand gradients]
```

The culling decision is discrete: it uses the same projection, radius, clipping,
and tile-bound formulas as the renderer, then retains a pair only when its tile
bounds overlap a selected tile. The active pair IDs gather the original means,
covariances, colors, opacities, and camera data. PyTorch's advanced-index
backward scatters compact-pair gradients back to the original Gaussian tensors.
Dense mode does not enter this pipeline.

For quaternion/scale inputs, sparse mode first builds a temporary covariance
from detached tensors solely for culling. Once culling produces `Q` active
Gaussian-camera pairs, it gathers `Q` quaternions and scales and constructs
only `Q` differentiable covariances for projection and backward. With direct
covariance input, it similarly uses `covars.detach()` to cull and gathers only
the active differentiable covariances. This preserves the culling result while
removing the dense quaternion/scale covariance autograd graph from sparse
backward. Dense mode retains its existing full covariance construction.

The pair list matters because a batched dense renderer starts from `B × C × N`
possible Gaussian-camera projections. Sparse tile selection normally makes only
`Q` of those pairs relevant. Projection, covariance backward, tile binning, and
compositing then scale with the compact set instead of every visible camera pair.
This is a rendering-system optimization: it does not alter Gaussian parameters,
analytical integration, the loss, or the reconstruction objective. A Gaussian
reconstruction/network benefits only when its training or evaluation procedure
actually requests a localized pixel set; full-image quality remains the dense
renderer’s exact quality when all pixels are requested.

Selected pixel IDs must be in `[0, width × height)` and unique within every
image. CUDA sorts `(image tile, local pixel)` keys, detects duplicates adjacent
to one another, and reports invalid input through the existing preprocessing
synchronization before creating any tile lookup. This keeps a full 16×16 tile
(256 unique selected pixels) valid without risking an out-of-bounds lookup.

`meta` for sparse mode is compact as well: `batch_ids`, `camera_ids`,
`image_ids`, `gaussian_ids`, `means2d`, `radii`, `pixel_indices`, and
`sparse=True`. This makes the pair reduction inspectable without reconstructing
`[B, C, N]` metadata.

#### Quality validation

`tests/test_sparse_rasterization.py` renders a dense image, gathers selected
pixels, and compares it with sparse RGB, alpha, and depth; it then compares
means, quaternions, scales, opacity, and color gradients. On the deterministic
two-batch/two-camera CUDA validation scene, the observed maximum and mean
absolute errors were all `0.0` for RGB, alpha, depth, and those gradients. The
test also covers multiple pixels per tile, invalid/duplicate pixel IDs, a full
256-pixel tile, and an empty active-pair case, where sparse output correctly
contains only the background and zero alpha.

Run it with:

```bash
PYTHONPATH=src pytest -q tests/test_sparse_rasterization.py
```

The main benefit is therefore compute and memory, not an image-quality trade:

- only active Gaussian-camera pairs build a differentiable projection graph and
  receive projection backward work;
- selected-pixel color, alpha, depth, `final_t`, and contributor state replace
  full-resolution output/state tensors;
- tile-local selections retain the largest pair reduction, while uniformly
  scattered pixels can activate many tiles and reduce the speedup.

### Compatibility API

```python
from analytical_gaussian_rasterization import (
    GaussianRasterizationSettings,
    GaussianRasterizer,
)

settings = GaussianRasterizationSettings(
    image_height=height,
    image_width=width,
    tanfovx=tanfovx,
    tanfovy=tanfovy,
    bg=background,
    scale_modifier=1.0,
    viewmatrix=view_matrix,
    projmatrix=projection_matrix,
    sh_degree=active_sh_degree,
    campos=camera_position,
    prefiltered=False,
    debug=False,
)

rasterizer = GaussianRasterizer(settings)
color, radii, depth, alpha = rasterizer(
    means3D=means_3d,
    means2D=screen_space_means,
    opacities=opacities,
    shs=spherical_harmonics,
    scales=scales,
    rotations=rotations,
)
```

Exactly one color representation must be supplied:

- `shs`, or
- `colors_precomp`

Exactly one covariance representation must be supplied:

- the `scales` and `rotations` pair, or
- `cov3D_precomp`

The outputs are:

- `color`: composited RGB image with shape `(3, H, W)`
- `radii`: screen-space radius for every Gaussian
- `depth`: alpha-weighted view-space depth with shape `(1, H, W)`
- `alpha`: accumulated Gaussian weight with shape `(1, H, W)`

When `debug=True`, a failing native call writes `snapshot_fw.dump` or
`snapshot_bw.dump` with CPU copies of its inputs.

## Building and testing

Build artifacts through the standardized frontend, not by invoking `setup.py`:

```bash
python -m build
pytest -s tests/test_rasterize_example.py tests/test_batched_rasterization.py
```

The visual integration test converts the bundled low-resolution Stanford Bunny
mesh into 453 colored Gaussians, renders it, exercises color/depth/alpha
gradients, and writes a visual result to:

```text
tmp/bunny.png
```

It can also be run directly after installing the package:

```bash
python tests/test_rasterize_example.py
```

The test and package build require CUDA because this project does not ship a
CPU-only implementation.

The batched integration test compares a fused two-scene, three-camera render
and its Gaussian gradients with repeated analytical renders. It also checks
dense/packed equality, an empty view, SH features, precomputed covariance,
expected depth, and feature channel chunking.

### Batched benchmark

The benchmark compares a single scene rendered with a view batch of one
(`B=1, C=1`) and four (`B=1, C=4`). Here, `C` is the number of camera views
processed by one fused rasterizer invocation. The repeated baseline invokes
the same analytical rasterizer once per view in a Python loop.

These measurements used an NVIDIA GeForce RTX 3060 Laptop GPU (6 GiB), an AMD
Ryzen 7 5800H, NVIDIA driver 595.71.05, Python 3.12.13, PyTorch 2.8.0+cu128,
and CUDA 12.8. The workload contains 50,000 float32 Gaussians with 25% visible,
uses `RGB+D`, and measures combined forward and backward time with CUDA events
after two warm-up iterations. Each result is the average of five iterations;
peak memory is PyTorch's peak allocated CUDA memory.

| Resolution | View batch | Dense | Dense/view | Dense peak | Packed | Packed peak | Repeated | Dense vs repeated |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256² | 1 | 30.89 ms | 30.89 ms | 49.7 MiB | 27.24 ms | 46.8 MiB | 27.08 ms | 0.88x |
| 256² | 4 | 67.20 ms | 16.80 ms | 110.0 MiB | 67.54 ms | 96.2 MiB | 107.58 ms | 1.60x |
| 512² | 1 | 27.38 ms | 27.38 ms | 60.3 MiB | 27.73 ms | 57.5 MiB | 27.37 ms | 1.00x |
| 512² | 4 | 70.28 ms | 17.57 ms | 151.4 MiB | 70.29 ms | 139.0 MiB | 109.16 ms | 1.55x |

At batch four, dense per-view throughput is 1.84x the batch-one throughput at
256² and 1.56x at 512². Packed mode produces the same rasterization while
reducing peak allocated memory for this sparse-visibility workload.

The images below are the fused RGB outputs from the 256² benchmark scene. The
batch-four result is arranged as a 2x2 camera-view montage.

| Batch 1 | Batch 4 |
|:---:|:---:|
| ![One fused camera view](assets/benchmark_batch_1_256.png) | ![Four fused camera views in a 2x2 montage](assets/benchmark_batch_4_256.png) |

Reproduce the benchmark with:

```bash
python benchmarks/benchmark_batched.py \
  --batch-sizes 1 4 --points 50000 --sizes 256 512 \
  --warmups 10 --iterations 30
```

Append `--save-images assets` to regenerate the rendered PNGs for every
requested resolution.

GPU timings vary with power limits, thermals, clocks, and other active work.

### Sparse-pixel benchmark

The same benchmark also compares dense, packed, repeated, and sparse-pixel
renders. Sparse rows use the compact `pixel_indices` API and report separate
forward, backward, and combined CUDA-event time, peak allocated CUDA memory,
selected pixels per image, and active 16×16 tiles per image. Its JSON output
records the complete 256²/512² × C=1/4 matrix, benchmark arguments, GPU/driver
state, PyTorch CUDA version, and `nvcc` toolkit version.

Sparse rows also include total Gaussian-camera pairs, compact active-pair count
and percentage, plus a diagnostic `prep/cull/proj/comp` forward breakdown for
pixel preprocessing, active-pair culling, compact differentiable projection,
and sparse compositing. These isolated stage timings are diagnostic and do not
sum to the full forward time, which also includes covariance, color, and output
assembly work.

Two deterministic sparse workloads make the tile-level tradeoff explicit:

- `tile-aware` activates 1%, 5%, 25%, or 100% of image tiles and selects one
  4×4 patch (16 pixels) in each active tile.
- `uniform` selects the identical number of unique pixels uniformly across the
  image, then reports how many tiles that scattered budget actually activates.

Tile-aware rows show the intended active-tile binning and compositing savings.
Uniform rows show when a small pixel budget still activates many tiles and thus
cannot avoid equivalent tile-level work. Both selections are synthetic benchmark
inputs; they do not implement a training or HDE sampling policy.

The primary 512², C=4 result below used the RTX 3060 Laptop GPU (6 GiB), driver
595.71.05, PyTorch 2.8.0+cu128, and CUDA 12.0 `nvcc` toolkit. The JSON artifact
records the full environment and all 256²/512² × C=1/4 results. Dense was
72.89 ms and 150.5 MiB for this workload. `Pairs` is the compact active
Gaussian-camera list, out of 200,000 possible pairs.

| Selection | Tile budget | Pixels/image | Active tiles | Pairs | Forward | Backward | Total | Dense/sparse | Peak |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| tile-aware | 1% | 176 | 11 | 1,400 (0.70%) | 3.28 ms | 3.58 ms | 6.86 ms | 10.62x | 24.5 MiB |
| uniform | 1% | 176 | 163 | 14,611 (7.31%) | 3.42 ms | 10.24 ms | 13.66 ms | 5.34x | 31.8 MiB |
| tile-aware | 5% | 832 | 52 | 7,331 (3.67%) | 3.45 ms | 5.91 ms | 9.36 ms | 7.79x | 27.5 MiB |
| uniform | 5% | 832 | 570 | 39,614 (19.81%) | 4.58 ms | 25.73 ms | 30.31 ms | 2.40x | 47.8 MiB |
| tile-aware | 25% | 4,096 | 256 | 26,235 (13.12%) | 3.87 ms | 17.32 ms | 21.19 ms | 3.44x | 39.8 MiB |
| uniform | 25% | 4,096 | 1,000 | 49,652 (24.83%) | 5.39 ms | 32.84 ms | 38.22 ms | 1.91x | 57.5 MiB |
| tile-aware | 100% | 16,384 | 1,024 | 50,000 (25.00%) | 5.52 ms | 32.90 ms | 38.42 ms | 1.90x | 60.3 MiB |
| uniform | 100% | 16,384 | 1,024 | 50,000 (25.00%) | 5.53 ms | 33.22 ms | 38.75 ms | 1.88x | 60.3 MiB |

At the 1% tile-aware budget, the active-pair list drops to 0.70% of all pairs,
cutting backward time from 65.80 ms to 3.58 ms and combined time by 10.62x.
The compact covariance graph is responsible for eliminating the former sparse
backward floor. Uniform pixels activate more tiles and pairs for the same pixel
budget, directly reducing that gain. Even at 100% active tiles, culling removes
the 75% of pairs that are outside the image, so compact projection remains
about twice as fast.

Run a one-case smoke check before collecting the full matrix:

```bash
CUDA_HOME=/usr python benchmarks/benchmark_batched.py --smoke \
  --json tmp/sparse_benchmark_smoke.json
```

Then collect publishable results with:

```bash
CUDA_HOME=/usr python benchmarks/benchmark_batched.py \
  --batch-sizes 1 4 --points 50000 --sizes 256 512 \
  --warmups 10 --iterations 30 --json tmp/sparse_benchmark.json
```

For a separate multi-view scaling row, append a C=16 workload without changing
the primary C=1/4 matrix:

```bash
CUDA_HOME=/usr python benchmarks/benchmark_batched.py \
  --include-16-views --sizes 512 --points 50000 \
  --warmups 10 --iterations 30 --json tmp/sparse_benchmark_c16.json
```

The C=16 result is useful for assessing how compact pair projection behaves as
the number of views grows. It remains a synthetic rendering benchmark, not a
camera-selection, HDE, or training-sampling method.

On the same machine, the 512²/C=16 1%-tile side run had 800,000 possible
Gaussian-camera pairs and a 257.93 ms, 509.9 MiB dense baseline:

| Selection | Active tiles/image | Pairs | Forward | Backward | Total | Dense/sparse | Peak |
|:--|--:|--:|--:|--:|--:|--:|--:|
| tile-aware | 11 | 5,630 (0.70%) | 3.67 ms | 4.67 ms | 8.34 ms | 30.93x | 28.8 MiB |
| uniform | 163 | 58,280 (7.29%) | 5.61 ms | 37.00 ms | 42.61 ms | 6.05x | 60.1 MiB |

This higher-view row reinforces the mechanism: local selections keep the active
pair fraction fixed while avoiding a dense `C × N` covariance/projection graph.
Scattered selections still activate many tiles and therefore many more pairs.

The benchmark accepts any available `nvcc` toolkit and prints a warning when it
differs from PyTorch's CUDA version; preserve that warning and the JSON metadata
with any reported measurements.

The example mesh comes from the
[Stanford 3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/).
See [assets/README.md](assets/README.md) for its source, checksum, attribution,
and redistribution terms.

## Provenance and citation

This implementation was extracted from the analytical rasterizer used by
[UMA](https://github.com/kv2000/UMA). If you use this implementation or find
it useful in your research, please cite the original UMA paper:

```bibtex
@article{zhu2026uma,
  title={UMA: Ultra-detailed Human Avatars via Multi-level Surface Alignment},
  author={Zhu, Heming and Sun, Guoxing and Theobalt, Christian and Habermann, Marc},
  journal={ACM Transactions on Graphics},
  publisher={Association for Computing Machinery},
  year={2026},
  doi={10.1145/3829365}
}
```

It is also derived from the differentiable rasterizer released with *3D
Gaussian Splatting for Real-Time Radiance Field Rendering*:

```bibtex
@Article{kerbl3Dgaussians,
  author  = {Kerbl, Bernhard and Kopanas, Georgios and Leimk{\"u}hler, Thomas and Drettakis, George},
  title   = {3D Gaussian Splatting for Real-Time Radiance Field Rendering},
  journal = {ACM Transactions on Graphics},
  number  = {4},
  volume  = {42},
  month   = {July},
  year    = {2023}
}
```

The analytical pixel integration is described in *Analytic-Splatting:
Anti-Aliased 3D Gaussian Splatting via Analytic Integration*:

```bibtex
@misc{liang2024analyticsplatting,
  title         = {Analytic-Splatting: Anti-Aliased 3D Gaussian Splatting via Analytic Integration},
  author        = {Zhihao Liang and Qi Zhang and Wenbo Hu and Ying Feng and Lei Zhu and Kui Jia},
  year          = {2024},
  eprint        = {2403.11056},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}
```

The fused batching layout is informed by
[gsplat](https://github.com/nerfstudio-project/gsplat), particularly its use of
image-aware tile/depth keys and dense/packed projection layouts:

```bibtex
@article{ye2025gsplat,
  title   = {gsplat: An Open-Source Library for Gaussian Splatting},
  author  = {Ye, Vickie and Li, Ruilong and Kerr, Justin and Turkulainen, Matias and Yi, Brent and Seiskari, Otto and Ye, Jianbo and Hu, Jeffrey and Tancik, Matthew and Kanazawa, Angjoo},
  journal = {Journal of Machine Learning Research},
  volume  = {26},
  number  = {34},
  pages   = {1--17},
  year    = {2025}
}
```
