/*
 * @Author: Luis Rodolfo Macias
 * @Email: mjluisrodolfo@gmail.com
 * @Date: 2026-08-02
 */

/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

#include <torch/extension.h>
#include "batched_rasterize.h"
#include "rasterize_points.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rasterize_gaussians", &RasterizeGaussiansCUDA);
  m.def("rasterize_gaussians_backward", &RasterizeGaussiansBackwardCUDA);
  m.def("mark_visible", &markVisible);
  m.def("rasterize_projected_batched", &rasterizeProjectedBatched);
  m.def("rasterize_projected_batched_backward", &rasterizeProjectedBatchedBackward);
  m.def("rasterize_projected_sparse_batched", &rasterizeProjectedSparseBatched);
  m.def("rasterize_projected_sparse_batched_backward", &rasterizeProjectedSparseBatchedBackward);
  m.def("preprocess_sparse_pixels", &preprocessSparsePixels);
  m.def("select_active_gaussian_pairs", &selectActiveGaussianPairs);
}
