/*
 * @Author: Luis Rodolfo Macias
 * @Email: mjluisrodolfo@gmail.com
 * @Date: 2026-08-02
 */

#pragma once

#include <torch/extension.h>
#include <tuple>

using BatchedForwardResult = std::tuple<
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
    torch::Tensor, torch::Tensor, torch::Tensor>;

using BatchedSparseForwardResult = std::tuple<
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
    torch::Tensor, torch::Tensor, torch::Tensor>;

using SparsePixelPreprocessResult = std::tuple<
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>;

using ActiveGaussianPairResult = std::tuple<
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>;

BatchedForwardResult rasterizeProjectedBatched(
    const torch::Tensor& means2d,
    const torch::Tensor& basis,
    const torch::Tensor& sigmas,
    const torch::Tensor& depths,
    const torch::Tensor& radii,
    const torch::Tensor& colors,
    const torch::Tensor& opacities,
    const torch::Tensor& image_ids,
    const torch::Tensor& backgrounds,
    int64_t width,
    int64_t height);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor, torch::Tensor, torch::Tensor>
rasterizeProjectedBatchedBackward(
    const torch::Tensor& means2d,
    const torch::Tensor& basis,
    const torch::Tensor& sigmas,
    const torch::Tensor& depths,
    const torch::Tensor& colors,
    const torch::Tensor& opacities,
    const torch::Tensor& image_ids,
    const torch::Tensor& backgrounds,
    const torch::Tensor& point_list,
    const torch::Tensor& ranges,
    const torch::Tensor& final_t,
    const torch::Tensor& n_contrib,
    const torch::Tensor& grad_color,
    const torch::Tensor& grad_alpha,
    const torch::Tensor& grad_depth,
    int64_t width,
    int64_t height);

BatchedSparseForwardResult rasterizeProjectedSparseBatched(
    const torch::Tensor& means2d,
    const torch::Tensor& basis,
    const torch::Tensor& sigmas,
    const torch::Tensor& depths,
    const torch::Tensor& radii,
    const torch::Tensor& colors,
    const torch::Tensor& opacities,
    const torch::Tensor& image_ids,
    const torch::Tensor& backgrounds,
    const torch::Tensor& pixel_indices,
    const torch::Tensor& pixel_order,
    const torch::Tensor& active_tiles,
    const torch::Tensor& pixel_ranges,
    const torch::Tensor& dense_to_active,
    int64_t width,
    int64_t height);

SparsePixelPreprocessResult preprocessSparsePixels(
    const torch::Tensor& pixel_indices,
    int64_t width,
    int64_t height);

ActiveGaussianPairResult selectActiveGaussianPairs(
    const torch::Tensor& means,
    const torch::Tensor& covars,
    const torch::Tensor& viewmats,
    const torch::Tensor& intrinsics,
    const torch::Tensor& dense_to_active,
    int64_t width,
    int64_t height,
    double near_plane,
    double far_plane,
    double radius_clip);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor, torch::Tensor, torch::Tensor>
rasterizeProjectedSparseBatchedBackward(
    const torch::Tensor& means2d,
    const torch::Tensor& basis,
    const torch::Tensor& sigmas,
    const torch::Tensor& depths,
    const torch::Tensor& colors,
    const torch::Tensor& opacities,
    const torch::Tensor& image_ids,
    const torch::Tensor& backgrounds,
    const torch::Tensor& pixel_indices,
    const torch::Tensor& pixel_order,
    const torch::Tensor& active_tiles,
    const torch::Tensor& pixel_ranges,
    const torch::Tensor& point_list,
    const torch::Tensor& ranges,
    const torch::Tensor& final_t,
    const torch::Tensor& n_contrib,
    const torch::Tensor& grad_color,
    const torch::Tensor& grad_alpha,
    const torch::Tensor& grad_depth,
    int64_t width,
    int64_t height);
