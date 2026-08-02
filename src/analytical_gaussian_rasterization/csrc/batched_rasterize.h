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
