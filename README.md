# Analytical Gaussian Rasterization

A differentiable PyTorch/CUDA rasterizer for 3D Gaussians that analytically
integrates each projected Gaussian over the pixel footprint. In addition to RGB
color and screen-space radii, it returns alpha-weighted view-space depth and an
alpha image, with gradients for color, depth, and alpha losses.

The package is distributed as `analytical-gaussian-rasterization` and imported
as `analytical_gaussian_rasterization`. It is intentionally distinct from
`diff-gaussian-rasterization`, so both implementations can be installed in the
same environment.

> **License:** this code inherits the Inria/MPII Gaussian Splatting license and
> is restricted to non-commercial research and evaluation. Read
> [LICENSE.md](LICENSE.md) before using or redistributing it.

## Requirements

- Linux
- Python 3.9 or newer
- An NVIDIA GPU and CUDA toolkit with `nvcc`
- A CUDA-enabled PyTorch installation compatible with the local CUDA toolkit
- A C++ compiler supported by the installed PyTorch version

Installation compiles a native extension against the active PyTorch/CUDA stack.
There is no CPU fallback and no just-in-time compilation during import.

## Installation

Install a published commit directly from GitHub:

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

Consumers using `uv` can mirror the build configuration used for other PyTorch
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
version = "0.1.0"
requires-dist = ["torch"]
```

Match the Torch constraint and CUDA index to the consuming project.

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
pytest -s tests/test_rasterize_example.py
```

The single integration test converts the bundled low-resolution Stanford Bunny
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

The example mesh comes from the
[Stanford 3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/).
See [assets/README.md](assets/README.md) for its source, checksum, attribution,
and redistribution terms.

## Provenance and citation

This implementation was extracted from the analytical rasterizer used by
[UMA](https://github.com/kv2000/UMA) and is derived from the differentiable
rasterizer released with *3D Gaussian Splatting for Real-Time Radiance Field
Rendering*:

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
