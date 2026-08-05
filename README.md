# Analytical Gaussian Rasterization

A differentiable PyTorch/CUDA rasterizer for 3D Gaussians that analytically
integrates each projected Gaussian over the pixel footprint. In addition to RGB
color and screen-space radii, it returns alpha-weighted view-space depth and an
alpha image, with gradients for color, depth, and alpha losses.

The package is distributed as `analytical-gaussian-rasterization` and imported
as `analytical_gaussian_rasterization`. It is intentionally distinct from
`diff-gaussian-rasterization`, so both implementations can be installed in the
same environment.

For the repository workflow used to develop and release this package, see the
[practical Git command reference](GIT_COMMANDS.md).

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

For a private repository accessed through SSH, use:

```toml
[project]
dependencies = [
  "torch>=2.0",
  "analytical-gaussian-rasterization @ git+ssh://git@github.com/luisrodolfo10/analytical-gaussian-rasterization.git@v0.2.2",
]
```

Then install the consuming project:

```bash
python -m pip install .
```

Before using either dependency declaration, publish the local release tag:

```bash
git push origin refs/tags/v0.2.2
```

To install another published commit directly from GitHub:

```bash
pip install "analytical-gaussian-rasterization @ git+https://github.com/<owner>/<repo>.git@<commit>"
```

For reproducible projects, declare the same direct reference in
`pyproject.toml`:

```toml
[project]
dependencies = [
  "analytical-gaussian-rasterization @ git+https://github.com/<owner>/<repo>.git@<commit>",
]
```

The project supports standard PEP 517 isolated builds. If PyTorch is already
installed and you want to guarantee that the extension builds against that exact
installation, install the build tools first and disable build isolation:

```bash
python -m pip install setuptools wheel ninja torch
python -m pip install --no-build-isolation .
```

For local development:

```bash
python -m pip install --no-build-isolation -e ".[test]"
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
  --warmups 2 --iterations 5
```

Append `--save-images assets` to regenerate the rendered PNGs for every
requested resolution.

GPU timings vary with power limits, thermals, clocks, and other active work.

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
