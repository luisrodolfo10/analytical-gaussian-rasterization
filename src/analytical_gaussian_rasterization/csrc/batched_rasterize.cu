/*
 * @Author: Luis Rodolfo Macias
 * @Email: mjluisrodolfo@gmail.com
 * @Date: 2026-08-02
 */

/*
 * Fused batched analytical compositor.
 *
 * The image id is part of every tile/depth sort key, following the batching
 * layout popularized by gsplat. Pixel weights retain Analytic-Splatting's
 * separable CDF integration.
 */

#include "batched_rasterize.h"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cub/cub.cuh>
#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <limits>

namespace {

constexpr int kTileX = 16;
constexpr int kTileY = 16;
constexpr int kBlockSize = kTileX * kTileY;
constexpr int kMaxChannels = 32;
constexpr float kTwoPi = 6.28318530717958647692f;
constexpr int kSparsePixelOutOfRange = 1;
constexpr int kSparsePixelDuplicate = 2;

__device__ __forceinline__ float approximateCdf(float x) {
    const float value = 1.6f * x + 0.07f * x * x * x;
    return tanhf(0.5f * value) * 0.5f + 0.5f;
}

__global__ void countTilesKernel(
    int64_t count,
    int tile_width,
    int tile_height,
    const float* means2d,
    const int32_t* radii,
    int32_t* tiles_touched) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const int radius = radii[index];
    if (radius <= 0) {
        tiles_touched[index] = 0;
        return;
    }
    const float x = means2d[index * 2];
    const float y = means2d[index * 2 + 1];
    const int min_x = max(0, min(tile_width, static_cast<int>(floorf((x - radius) / kTileX))));
    const int max_x = max(0, min(tile_width, static_cast<int>(ceilf((x + radius) / kTileX))));
    const int min_y = max(0, min(tile_height, static_cast<int>(floorf((y - radius) / kTileY))));
    const int max_y = max(0, min(tile_height, static_cast<int>(ceilf((y + radius) / kTileY))));
    tiles_touched[index] = (max_x - min_x) * (max_y - min_y);
}

__global__ void duplicateKernel(
    int64_t count,
    int tile_width,
    int tile_height,
    const float* means2d,
    const float* depths,
    const int32_t* radii,
    const int64_t* image_ids,
    const int32_t* offsets,
    uint64_t* keys,
    int32_t* values) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count || radii[index] <= 0) return;
    uint32_t output = index == 0 ? 0 : static_cast<uint32_t>(offsets[index - 1]);
    const float x = means2d[index * 2];
    const float y = means2d[index * 2 + 1];
    const int radius = radii[index];
    const int min_x = max(0, min(tile_width, static_cast<int>(floorf((x - radius) / kTileX))));
    const int max_x = max(0, min(tile_width, static_cast<int>(ceilf((x + radius) / kTileX))));
    const int min_y = max(0, min(tile_height, static_cast<int>(floorf((y - radius) / kTileY))));
    const int max_y = max(0, min(tile_height, static_cast<int>(ceilf((y + radius) / kTileY))));
    const uint32_t depth_bits = __float_as_uint(depths[index]);
    const uint64_t image_tile_base = static_cast<uint64_t>(image_ids[index]) * tile_width * tile_height;
    for (int tile_y = min_y; tile_y < max_y; ++tile_y) {
        for (int tile_x = min_x; tile_x < max_x; ++tile_x) {
            const uint64_t image_tile = image_tile_base + tile_y * tile_width + tile_x;
            keys[output] = (image_tile << 32) | depth_bits;
            values[output] = static_cast<int32_t>(index);
            ++output;
        }
    }
}

__global__ void identifyRangesKernel(
    int64_t count,
    const uint64_t* keys,
    int2* ranges) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const uint32_t current = static_cast<uint32_t>(keys[index] >> 32);
    if (index == 0) ranges[current].x = 0;
    if (index > 0) {
        const uint32_t previous = static_cast<uint32_t>(keys[index - 1] >> 32);
        if (current != previous) {
            ranges[previous].y = static_cast<int32_t>(index);
            ranges[current].x = static_cast<int32_t>(index);
        }
    }
    if (index == count - 1) ranges[current].y = static_cast<int32_t>(count);
}

__global__ __launch_bounds__(kBlockSize) void renderForwardKernel(
    int image_count,
    int width,
    int height,
    int tile_width,
    int channels,
    const float* means2d,
    const float* basis,
    const float* sigmas,
    const float* depths,
    const float* colors,
    const float* opacities,
    const int64_t* image_ids,
    const float* backgrounds,
    const int32_t* point_list,
    const int2* ranges,
    float* output_color,
    float* output_alpha,
    float* output_depth,
    float* final_t,
    int32_t* n_contrib) {
    const int tiles_per_image = tile_width * ((height + kTileY - 1) / kTileY);
    const int image_tile = blockIdx.x;
    const int image = image_tile / tiles_per_image;
    if (image >= image_count) return;
    const int local_tile = image_tile - image * tiles_per_image;
    const int tile_y = local_tile / tile_width;
    const int tile_x = local_tile - tile_y * tile_width;
    const int px = tile_x * kTileX + threadIdx.x;
    const int py = tile_y * kTileY + threadIdx.y;
    const bool inside = px < width && py < height;
    const int pixel = py * width + px;
    const int2 range = ranges[image_tile];

    __shared__ float shared_means[kBlockSize * 2];
    __shared__ float shared_basis[kBlockSize * 4];
    __shared__ float shared_sigmas[kBlockSize * 2];
    __shared__ float shared_depths[kBlockSize];
    __shared__ float shared_opacities[kBlockSize];
    extern __shared__ float shared_colors[];

    float transmittance = 1.0f;
    float accumulated[kMaxChannels] = {0.0f};
    float accumulated_alpha = 0.0f;
    float accumulated_depth = 0.0f;
    int contributor = 0;
    int last_contributor = 0;
    bool done = !inside;
    int remaining = range.y - range.x;
    const int rounds = (remaining + kBlockSize - 1) / kBlockSize;
    const int rank = threadIdx.y * kTileX + threadIdx.x;

    for (int round = 0; round < rounds; ++round, remaining -= kBlockSize) {
        if (__syncthreads_count(done) == kBlockSize) break;
        const int position = round * kBlockSize + rank;
        if (range.x + position < range.y) {
            const int id = point_list[range.x + position];
            shared_means[rank * 2] = means2d[id * 2];
            shared_means[rank * 2 + 1] = means2d[id * 2 + 1];
            #pragma unroll
            for (int k = 0; k < 4; ++k) shared_basis[rank * 4 + k] = basis[id * 4 + k];
            shared_sigmas[rank * 2] = sigmas[id * 2];
            shared_sigmas[rank * 2 + 1] = sigmas[id * 2 + 1];
            shared_depths[rank] = depths[id];
            shared_opacities[rank] = opacities[id];
            for (int channel = 0; channel < channels; ++channel)
                shared_colors[channel * kBlockSize + rank] = colors[id * channels + channel];
        }
        __syncthreads();
        const int batch_size = min(kBlockSize, remaining);
        for (int j = 0; !done && j < batch_size; ++j) {
            ++contributor;
            const float dx = static_cast<float>(px) - shared_means[j * 2];
            const float dy = static_cast<float>(py) - shared_means[j * 2 + 1];
            const float u = dx * shared_basis[j * 4] + dy * shared_basis[j * 4 + 1];
            const float v = dx * shared_basis[j * 4 + 2] + dy * shared_basis[j * 4 + 3];
            const float sigma_u = fmaxf(shared_sigmas[j * 2], 1e-8f);
            const float sigma_v = fmaxf(shared_sigmas[j * 2 + 1], 1e-8f);
            const float iu = sigma_u * (approximateCdf((u + 0.5f) / sigma_u) - approximateCdf((u - 0.5f) / sigma_u));
            const float iv = sigma_v * (approximateCdf((v + 0.5f) / sigma_v) - approximateCdf((v - 0.5f) / sigma_v));
            const float integral = kTwoPi * iu * iv;
            const float alpha = fminf(0.99f, shared_opacities[j] * integral);
            if (alpha < 1.0f / 255.0f) continue;
            const float next_t = transmittance * (1.0f - alpha);
            if (next_t < 0.0001f) {
                done = true;
                continue;
            }
            const float weight = alpha * transmittance;
            for (int channel = 0; channel < channels; ++channel)
                accumulated[channel] += shared_colors[channel * kBlockSize + j] * weight;
            accumulated_alpha += weight;
            accumulated_depth += shared_depths[j] * weight;
            transmittance = next_t;
            last_contributor = contributor;
        }
        __syncthreads();
    }
    if (inside) {
        const int output_pixel = image * width * height + pixel;
        for (int channel = 0; channel < channels; ++channel)
            output_color[output_pixel * channels + channel] = accumulated[channel] + transmittance * backgrounds[image * channels + channel];
        output_alpha[output_pixel] = accumulated_alpha;
        output_depth[output_pixel] = accumulated_depth;
        final_t[output_pixel] = transmittance;
        n_contrib[output_pixel] = last_contributor;
    }
}

__global__ __launch_bounds__(kBlockSize) void renderBackwardKernel(
    int image_count,
    int width,
    int height,
    int tile_width,
    int channels,
    const float* means2d,
    const float* basis,
    const float* sigmas,
    const float* depths,
    const float* colors,
    const float* opacities,
    const float* backgrounds,
    const int32_t* point_list,
    const int2* ranges,
    const float* final_t,
    const int32_t* n_contrib,
    const float* grad_color,
    const float* grad_alpha,
    const float* grad_depth,
    float* grad_means2d,
    float* grad_basis,
    float* grad_sigmas,
    float* grad_depths,
    float* grad_colors,
    float* grad_opacities) {
    const int tile_height = (height + kTileY - 1) / kTileY;
    const int tiles_per_image = tile_width * tile_height;
    const int image_tile = blockIdx.x;
    const int image = image_tile / tiles_per_image;
    if (image >= image_count) return;
    const int local_tile = image_tile - image * tiles_per_image;
    const int tile_y = local_tile / tile_width;
    const int tile_x = local_tile - tile_y * tile_width;
    const int px = tile_x * kTileX + threadIdx.x;
    const int py = tile_y * kTileY + threadIdx.y;
    const bool inside = px < width && py < height;
    const int pixel = py * width + px;
    const int output_pixel = image * width * height + pixel;
    const int2 range = ranges[image_tile];
    const int rank = threadIdx.y * kTileX + threadIdx.x;

    __shared__ int32_t shared_ids[kBlockSize];
    __shared__ float shared_means[kBlockSize * 2];
    __shared__ float shared_basis[kBlockSize * 4];
    __shared__ float shared_sigmas[kBlockSize * 2];
    __shared__ float shared_depths[kBlockSize];
    __shared__ float shared_opacities[kBlockSize];
    extern __shared__ float shared_colors[];

    float transmittance = inside ? final_t[output_pixel] : 0.0f;
    float accumulated[kMaxChannels] = {0.0f};
    float last_color[kMaxChannels] = {0.0f};
    float pixel_grad[kMaxChannels] = {0.0f};
    float accumulated_depth = 0.0f;
    float last_depth = 0.0f;
    float accumulated_alpha = 0.0f;
    float last_alpha = 0.0f;
    const float alpha_grad = inside ? grad_alpha[output_pixel] : 0.0f;
    const float depth_grad = inside ? grad_depth[output_pixel] : 0.0f;
    if (inside) {
        for (int channel = 0; channel < channels; ++channel)
            pixel_grad[channel] = grad_color[output_pixel * channels + channel];
    }
    int remaining = range.y - range.x;
    int contributor = remaining;
    const int last_contributor = inside ? n_contrib[output_pixel] : 0;
    bool done = !inside;
    const int rounds = (remaining + kBlockSize - 1) / kBlockSize;

    for (int round = 0; round < rounds; ++round, remaining -= kBlockSize) {
        __syncthreads();
        const int position = round * kBlockSize + rank;
        if (range.x + position < range.y) {
            const int id = point_list[range.y - position - 1];
            shared_ids[rank] = id;
            shared_means[rank * 2] = means2d[id * 2];
            shared_means[rank * 2 + 1] = means2d[id * 2 + 1];
            #pragma unroll
            for (int k = 0; k < 4; ++k) shared_basis[rank * 4 + k] = basis[id * 4 + k];
            shared_sigmas[rank * 2] = sigmas[id * 2];
            shared_sigmas[rank * 2 + 1] = sigmas[id * 2 + 1];
            shared_depths[rank] = depths[id];
            shared_opacities[rank] = opacities[id];
            for (int channel = 0; channel < channels; ++channel)
                shared_colors[channel * kBlockSize + rank] = colors[id * channels + channel];
        }
        __syncthreads();
        const int batch_size = min(kBlockSize, remaining);
        for (int j = 0; !done && j < batch_size; ++j) {
            --contributor;
            if (contributor >= last_contributor) continue;
            const int id = shared_ids[j];
            const float dx = static_cast<float>(px) - shared_means[j * 2];
            const float dy = static_cast<float>(py) - shared_means[j * 2 + 1];
            const float b0 = shared_basis[j * 4];
            const float b1 = shared_basis[j * 4 + 1];
            const float b2 = shared_basis[j * 4 + 2];
            const float b3 = shared_basis[j * 4 + 3];
            const float u = dx * b0 + dy * b1;
            const float v = dx * b2 + dy * b3;
            const float su = fmaxf(shared_sigmas[j * 2], 1e-8f);
            const float sv = fmaxf(shared_sigmas[j * 2 + 1], 1e-8f);
            const float u2 = (u + 0.5f) / su;
            const float u1 = (u - 0.5f) / su;
            const float v2 = (v + 0.5f) / sv;
            const float v1 = (v - 0.5f) / sv;
            const float cu2 = approximateCdf(u2), cu1 = approximateCdf(u1);
            const float cv2 = approximateCdf(v2), cv1 = approximateCdf(v1);
            const float iu = su * (cu2 - cu1);
            const float iv = sv * (cv2 - cv1);
            const float integral = kTwoPi * iu * iv;
            const float alpha = fminf(0.99f, shared_opacities[j] * integral);
            if (alpha < 1.0f / 255.0f) continue;
            transmittance /= (1.0f - alpha);
            const float color_weight = alpha * transmittance;
            float grad_opacity_alpha = 0.0f;
            for (int channel = 0; channel < channels; ++channel) {
                const float color = shared_colors[channel * kBlockSize + j];
                accumulated[channel] = last_alpha * last_color[channel] + (1.0f - last_alpha) * accumulated[channel];
                last_color[channel] = color;
                grad_opacity_alpha += (color - accumulated[channel]) * pixel_grad[channel];
                atomicAdd(grad_colors + id * channels + channel, color_weight * pixel_grad[channel]);
            }
            accumulated_depth = last_alpha * last_depth + (1.0f - last_alpha) * accumulated_depth;
            last_depth = shared_depths[j];
            grad_opacity_alpha += (last_depth - accumulated_depth) * depth_grad;
            atomicAdd(grad_depths + id, color_weight * depth_grad);
            accumulated_alpha = last_alpha + (1.0f - last_alpha) * accumulated_alpha;
            grad_opacity_alpha += (1.0f - accumulated_alpha) * alpha_grad;
            grad_opacity_alpha *= transmittance;
            last_alpha = alpha;
            float background_dot = 0.0f;
            for (int channel = 0; channel < channels; ++channel)
                background_dot += backgrounds[image * channels + channel] * pixel_grad[channel];
            grad_opacity_alpha += (-final_t[output_pixel] / (1.0f - alpha)) * background_dot;

            const float dcu2 = (1.6f + 0.21f * u2 * u2) * cu2 * (1.0f - cu2);
            const float dcu1 = (1.6f + 0.21f * u1 * u1) * cu1 * (1.0f - cu1);
            const float dcv2 = (1.6f + 0.21f * v2 * v2) * cv2 * (1.0f - cv2);
            const float dcv1 = (1.6f + 0.21f * v1 * v1) * cv1 * (1.0f - cv1);
            const float d_integral_diu = kTwoPi * iv;
            const float d_integral_div = kTwoPi * iu;
            const float d_integral_du = d_integral_diu * (dcu2 - dcu1);
            const float d_integral_dv = d_integral_div * (dcv2 - dcv1);
            const float d_iu_dsu = (cu2 - cu1) - dcu2 * u2 + dcu1 * u1;
            const float d_iv_dsv = (cv2 - cv1) - dcv2 * v2 + dcv1 * v1;
            const float grad_integral = shared_opacities[j] * grad_opacity_alpha;
            atomicAdd(grad_means2d + id * 2, -grad_integral * (d_integral_du * b0 + d_integral_dv * b2));
            atomicAdd(grad_means2d + id * 2 + 1, -grad_integral * (d_integral_du * b1 + d_integral_dv * b3));
            atomicAdd(grad_basis + id * 4, grad_integral * d_integral_du * dx);
            atomicAdd(grad_basis + id * 4 + 1, grad_integral * d_integral_du * dy);
            atomicAdd(grad_basis + id * 4 + 2, grad_integral * d_integral_dv * dx);
            atomicAdd(grad_basis + id * 4 + 3, grad_integral * d_integral_dv * dy);
            atomicAdd(grad_sigmas + id * 2, grad_integral * d_integral_diu * d_iu_dsu);
            atomicAdd(grad_sigmas + id * 2 + 1, grad_integral * d_integral_div * d_iv_dsv);
            atomicAdd(grad_opacities + id, integral * grad_opacity_alpha);
        }
    }
}

// Build a compact, tile-sorted pixel list without materializing an image-sized output.
__global__ void buildPixelTileKeysKernel(
    int64_t count, int pixels_per_image, int width, int height, int tile_width, int tile_height,
    const int64_t* pixel_indices, uint64_t* keys, int32_t* values, int32_t* error_flags) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const int image = index / pixels_per_image;
    const int64_t pixel_id = pixel_indices[index];
    if (pixel_id < 0 || pixel_id >= static_cast<int64_t>(width) * height) {
        atomicOr(error_flags, kSparsePixelOutOfRange);
        keys[index] = 0;
        values[index] = static_cast<int32_t>(index);
        return;
    }
    const int x = pixel_id % width;
    const int y = pixel_id / width;
    const uint64_t image_tile_id = static_cast<uint64_t>(image * tile_width * tile_height) + (y / kTileY) * tile_width + x / kTileX;
    const uint64_t local_pixel_id = static_cast<uint64_t>(y % kTileY) * kTileX + x % kTileX;
    keys[index] = (image_tile_id << 8) | local_pixel_id;
    values[index] = static_cast<int32_t>(index);
}

// Extract dense image-tile ids from pixel sort keys for tile-level run encoding.
__global__ void extractImageTileKeysKernel(int64_t count, const uint64_t* pixel_keys, uint64_t* tile_keys) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) tile_keys[index] = pixel_keys[index] >> 8;
}

// Flag identical selected pixels after their tile/local-pixel sort.
__global__ void detectDuplicatePixelKeysKernel(int64_t count, const uint64_t* pixel_keys, int32_t* error_flags) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index > 0 && index < count && pixel_keys[index] == pixel_keys[index - 1])
        atomicOr(error_flags, kSparsePixelDuplicate);
}

// Convert run-length encoded selected-pixel counts into compact tile ranges.
__global__ void offsetsToRangesKernel(int count, const int32_t* offsets, int2* ranges) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    ranges[index].x = index == 0 ? 0 : offsets[index - 1];
    ranges[index].y = offsets[index];
}

// Map every dense image-tile id to its compact active-tile id.
__global__ void buildActiveTileLookupKernel(int count, const int64_t* active_tiles, int32_t* dense_to_active) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    dense_to_active[active_tiles[index]] = index;
}

// Count only Gaussian intersections whose tiles contain selected pixels.
__global__ void countSparseTilesKernel(
    int64_t count, int tile_width, int tile_height, const float* means2d,
    const int32_t* radii, const int64_t* image_ids, const int32_t* dense_to_active,
    int32_t* tiles_touched) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const int radius = radii[index];
    if (radius <= 0) { tiles_touched[index] = 0; return; }
    const float x = means2d[index * 2];
    const float y = means2d[index * 2 + 1];
    const int min_x = max(0, min(tile_width, static_cast<int>(floorf((x - radius) / kTileX))));
    const int max_x = max(0, min(tile_width, static_cast<int>(ceilf((x + radius) / kTileX))));
    const int min_y = max(0, min(tile_height, static_cast<int>(floorf((y - radius) / kTileY))));
    const int max_y = max(0, min(tile_height, static_cast<int>(ceilf((y + radius) / kTileY))));
    const int64_t base = image_ids[index] * tile_width * tile_height;
    int touched = 0;
    for (int tile_y = min_y; tile_y < max_y; ++tile_y)
        for (int tile_x = min_x; tile_x < max_x; ++tile_x)
            touched += dense_to_active[base + tile_y * tile_width + tile_x] >= 0;
    tiles_touched[index] = touched;
}

// Emit depth-sort keys only for compact active tiles overlapping each Gaussian.
__global__ void duplicateSparseKernel(
    int64_t count, int tile_width, int tile_height, const float* means2d,
    const float* depths, const int32_t* radii, const int64_t* image_ids,
    const int32_t* dense_to_active, const int32_t* offsets, uint64_t* keys,
    int32_t* values) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count || radii[index] <= 0) return;
    uint32_t output = index == 0 ? 0 : static_cast<uint32_t>(offsets[index - 1]);
    const float x = means2d[index * 2];
    const float y = means2d[index * 2 + 1];
    const int radius = radii[index];
    const int min_x = max(0, min(tile_width, static_cast<int>(floorf((x - radius) / kTileX))));
    const int max_x = max(0, min(tile_width, static_cast<int>(ceilf((x + radius) / kTileX))));
    const int min_y = max(0, min(tile_height, static_cast<int>(floorf((y - radius) / kTileY))));
    const int max_y = max(0, min(tile_height, static_cast<int>(ceilf((y + radius) / kTileY))));
    const int64_t base = image_ids[index] * tile_width * tile_height;
    const uint32_t depth_bits = __float_as_uint(depths[index]);
    for (int tile_y = min_y; tile_y < max_y; ++tile_y) {
        for (int tile_x = min_x; tile_x < max_x; ++tile_x) {
            const int active_tile = dense_to_active[base + tile_y * tile_width + tile_x];
            if (active_tile >= 0) {
                keys[output] = (static_cast<uint64_t>(active_tile) << 32) | depth_bits;
                values[output++] = static_cast<int32_t>(index);
            }
        }
    }
}

// Composite selected pixels only, with one block assigned to each active tile.
__global__ __launch_bounds__(kBlockSize) void renderSparseForwardKernel(
    int width, int tile_width, int tile_height, int channels,
    const float* means2d, const float* basis, const float* sigmas,
    const float* depths, const float* colors, const float* opacities,
    const float* backgrounds, const int64_t* pixel_indices, const int32_t* pixel_order,
    const int64_t* active_tiles, const int2* pixel_ranges, const int32_t* point_list,
    const int2* ranges, float* output_color, float* output_alpha, float* output_depth,
    float* final_t, int32_t* n_contrib) {
    const int active_tile = blockIdx.x;
    const int rank = threadIdx.x;
    const int2 pixel_range = pixel_ranges[active_tile];
    const bool selected = rank < pixel_range.y - pixel_range.x;
    const int output_pixel = selected ? pixel_order[pixel_range.x + rank] : 0;
    const int pixel_id = selected ? static_cast<int>(pixel_indices[output_pixel]) : 0;
    const int px = pixel_id % width;
    const int py = pixel_id / width;
    const int image = static_cast<int>(active_tiles[active_tile] / (tile_width * tile_height));
    const int2 range = ranges[active_tile];

    __shared__ float shared_means[kBlockSize * 2];
    __shared__ float shared_basis[kBlockSize * 4];
    __shared__ float shared_sigmas[kBlockSize * 2];
    __shared__ float shared_depths[kBlockSize];
    __shared__ float shared_opacities[kBlockSize];
    extern __shared__ float shared_colors[];
    float transmittance = 1.0f;
    float accumulated[kMaxChannels] = {0.0f};
    float accumulated_alpha = 0.0f, accumulated_depth = 0.0f;
    int contributor = 0, last_contributor = 0;
    bool done = !selected;
    int remaining = range.y - range.x;
    const int rounds = (remaining + kBlockSize - 1) / kBlockSize;
    for (int round = 0; round < rounds; ++round, remaining -= kBlockSize) {
        if (__syncthreads_count(done) == kBlockSize) break;
        const int position = round * kBlockSize + rank;
        if (range.x + position < range.y) {
            const int id = point_list[range.x + position];
            shared_means[rank * 2] = means2d[id * 2]; shared_means[rank * 2 + 1] = means2d[id * 2 + 1];
            #pragma unroll
            for (int k = 0; k < 4; ++k) shared_basis[rank * 4 + k] = basis[id * 4 + k];
            shared_sigmas[rank * 2] = sigmas[id * 2]; shared_sigmas[rank * 2 + 1] = sigmas[id * 2 + 1];
            shared_depths[rank] = depths[id]; shared_opacities[rank] = opacities[id];
            for (int channel = 0; channel < channels; ++channel)
                shared_colors[channel * kBlockSize + rank] = colors[id * channels + channel];
        }
        __syncthreads();
        const int batch_size = min(kBlockSize, remaining);
        for (int j = 0; !done && j < batch_size; ++j) {
            ++contributor;
            const float dx = static_cast<float>(px) - shared_means[j * 2];
            const float dy = static_cast<float>(py) - shared_means[j * 2 + 1];
            const float u = dx * shared_basis[j * 4] + dy * shared_basis[j * 4 + 1];
            const float v = dx * shared_basis[j * 4 + 2] + dy * shared_basis[j * 4 + 3];
            const float su = fmaxf(shared_sigmas[j * 2], 1e-8f), sv = fmaxf(shared_sigmas[j * 2 + 1], 1e-8f);
            const float iu = su * (approximateCdf((u + 0.5f) / su) - approximateCdf((u - 0.5f) / su));
            const float iv = sv * (approximateCdf((v + 0.5f) / sv) - approximateCdf((v - 0.5f) / sv));
            const float integral = kTwoPi * iu * iv;
            const float alpha = fminf(0.99f, shared_opacities[j] * integral);
            if (alpha < 1.0f / 255.0f) continue;
            const float next_t = transmittance * (1.0f - alpha);
            if (next_t < 0.0001f) { done = true; continue; }
            const float weight = alpha * transmittance;
            for (int channel = 0; channel < channels; ++channel)
                accumulated[channel] += shared_colors[channel * kBlockSize + j] * weight;
            accumulated_alpha += weight; accumulated_depth += shared_depths[j] * weight;
            transmittance = next_t; last_contributor = contributor;
        }
        __syncthreads();
    }
    if (selected) {
        for (int channel = 0; channel < channels; ++channel)
            output_color[output_pixel * channels + channel] = accumulated[channel] + transmittance * backgrounds[image * channels + channel];
        output_alpha[output_pixel] = accumulated_alpha; output_depth[output_pixel] = accumulated_depth;
        final_t[output_pixel] = transmittance; n_contrib[output_pixel] = last_contributor;
    }
}

// Replay the analytical compositor for the selected pixels and accumulate Gaussian gradients.
__global__ __launch_bounds__(kBlockSize) void renderSparseBackwardKernel(
    int width, int tile_width, int tile_height, int channels, const float* means2d, const float* basis,
    const float* sigmas, const float* depths, const float* colors, const float* opacities,
    const float* backgrounds, const int64_t* pixel_indices, const int32_t* pixel_order,
    const int64_t* active_tiles, const int2* pixel_ranges, const int32_t* point_list,
    const int2* ranges, const float* final_t, const int32_t* n_contrib,
    const float* grad_color, const float* grad_alpha, const float* grad_depth,
    float* grad_means2d, float* grad_basis, float* grad_sigmas, float* grad_depths,
    float* grad_colors, float* grad_opacities) {
    const int active_tile = blockIdx.x, rank = threadIdx.x;
    const int2 pixel_range = pixel_ranges[active_tile];
    const bool selected = rank < pixel_range.y - pixel_range.x;
    const int output_pixel = selected ? pixel_order[pixel_range.x + rank] : 0;
    const int pixel_id = selected ? static_cast<int>(pixel_indices[output_pixel]) : 0;
    const int px = pixel_id % width, py = pixel_id / width;
    const int image = static_cast<int>(active_tiles[active_tile] / (tile_width * tile_height));
    const int2 range = ranges[active_tile];
    __shared__ int32_t shared_ids[kBlockSize];
    __shared__ float shared_means[kBlockSize * 2], shared_basis[kBlockSize * 4], shared_sigmas[kBlockSize * 2];
    __shared__ float shared_depths[kBlockSize], shared_opacities[kBlockSize];
    extern __shared__ float shared_colors[];
    float transmittance = selected ? final_t[output_pixel] : 0.0f;
    float accumulated[kMaxChannels] = {0.0f}, last_color[kMaxChannels] = {0.0f}, pixel_grad[kMaxChannels] = {0.0f};
    float accumulated_depth = 0.0f, last_depth = 0.0f, accumulated_alpha = 0.0f, last_alpha = 0.0f;
    const float alpha_grad = selected ? grad_alpha[output_pixel] : 0.0f;
    const float depth_grad = selected ? grad_depth[output_pixel] : 0.0f;
    if (selected) for (int channel = 0; channel < channels; ++channel) pixel_grad[channel] = grad_color[output_pixel * channels + channel];
    int remaining = range.y - range.x, contributor = remaining;
    const int last_contributor = selected ? n_contrib[output_pixel] : 0;
    bool done = !selected;
    const int rounds = (remaining + kBlockSize - 1) / kBlockSize;
    for (int round = 0; round < rounds; ++round, remaining -= kBlockSize) {
        __syncthreads();
        const int position = round * kBlockSize + rank;
        if (range.x + position < range.y) {
            const int id = point_list[range.y - position - 1]; shared_ids[rank] = id;
            shared_means[rank * 2] = means2d[id * 2]; shared_means[rank * 2 + 1] = means2d[id * 2 + 1];
            #pragma unroll
            for (int k = 0; k < 4; ++k) shared_basis[rank * 4 + k] = basis[id * 4 + k];
            shared_sigmas[rank * 2] = sigmas[id * 2]; shared_sigmas[rank * 2 + 1] = sigmas[id * 2 + 1];
            shared_depths[rank] = depths[id]; shared_opacities[rank] = opacities[id];
            for (int channel = 0; channel < channels; ++channel) shared_colors[channel * kBlockSize + rank] = colors[id * channels + channel];
        }
        __syncthreads();
        const int batch_size = min(kBlockSize, remaining);
        for (int j = 0; !done && j < batch_size; ++j) {
            --contributor;
            if (contributor >= last_contributor) continue;
            const int id = shared_ids[j];
            const float dx = static_cast<float>(px) - shared_means[j * 2], dy = static_cast<float>(py) - shared_means[j * 2 + 1];
            const float b0 = shared_basis[j * 4], b1 = shared_basis[j * 4 + 1], b2 = shared_basis[j * 4 + 2], b3 = shared_basis[j * 4 + 3];
            const float u = dx * b0 + dy * b1, v = dx * b2 + dy * b3;
            const float su = fmaxf(shared_sigmas[j * 2], 1e-8f), sv = fmaxf(shared_sigmas[j * 2 + 1], 1e-8f);
            const float u2 = (u + 0.5f) / su, u1 = (u - 0.5f) / su, v2 = (v + 0.5f) / sv, v1 = (v - 0.5f) / sv;
            const float cu2 = approximateCdf(u2), cu1 = approximateCdf(u1), cv2 = approximateCdf(v2), cv1 = approximateCdf(v1);
            const float iu = su * (cu2 - cu1), iv = sv * (cv2 - cv1), integral = kTwoPi * iu * iv;
            const float alpha = fminf(0.99f, shared_opacities[j] * integral);
            if (alpha < 1.0f / 255.0f) continue;
            transmittance /= (1.0f - alpha); const float color_weight = alpha * transmittance;
            float grad_opacity_alpha = 0.0f;
            for (int channel = 0; channel < channels; ++channel) {
                const float color = shared_colors[channel * kBlockSize + j];
                accumulated[channel] = last_alpha * last_color[channel] + (1.0f - last_alpha) * accumulated[channel]; last_color[channel] = color;
                grad_opacity_alpha += (color - accumulated[channel]) * pixel_grad[channel];
                atomicAdd(grad_colors + id * channels + channel, color_weight * pixel_grad[channel]);
            }
            accumulated_depth = last_alpha * last_depth + (1.0f - last_alpha) * accumulated_depth; last_depth = shared_depths[j];
            grad_opacity_alpha += (last_depth - accumulated_depth) * depth_grad; atomicAdd(grad_depths + id, color_weight * depth_grad);
            accumulated_alpha = last_alpha + (1.0f - last_alpha) * accumulated_alpha; grad_opacity_alpha += (1.0f - accumulated_alpha) * alpha_grad;
            grad_opacity_alpha *= transmittance; last_alpha = alpha;
            float background_dot = 0.0f;
            for (int channel = 0; channel < channels; ++channel) background_dot += backgrounds[image * channels + channel] * pixel_grad[channel];
            grad_opacity_alpha += (-final_t[output_pixel] / (1.0f - alpha)) * background_dot;
            const float dcu2 = (1.6f + 0.21f * u2 * u2) * cu2 * (1.0f - cu2), dcu1 = (1.6f + 0.21f * u1 * u1) * cu1 * (1.0f - cu1);
            const float dcv2 = (1.6f + 0.21f * v2 * v2) * cv2 * (1.0f - cv2), dcv1 = (1.6f + 0.21f * v1 * v1) * cv1 * (1.0f - cv1);
            const float d_integral_diu = kTwoPi * iv, d_integral_div = kTwoPi * iu;
            const float d_integral_du = d_integral_diu * (dcu2 - dcu1), d_integral_dv = d_integral_div * (dcv2 - dcv1);
            const float d_iu_dsu = (cu2 - cu1) - dcu2 * u2 + dcu1 * u1, d_iv_dsv = (cv2 - cv1) - dcv2 * v2 + dcv1 * v1;
            const float grad_integral = shared_opacities[j] * grad_opacity_alpha;
            atomicAdd(grad_means2d + id * 2, -grad_integral * (d_integral_du * b0 + d_integral_dv * b2));
            atomicAdd(grad_means2d + id * 2 + 1, -grad_integral * (d_integral_du * b1 + d_integral_dv * b3));
            atomicAdd(grad_basis + id * 4, grad_integral * d_integral_du * dx); atomicAdd(grad_basis + id * 4 + 1, grad_integral * d_integral_du * dy);
            atomicAdd(grad_basis + id * 4 + 2, grad_integral * d_integral_dv * dx); atomicAdd(grad_basis + id * 4 + 3, grad_integral * d_integral_dv * dy);
            atomicAdd(grad_sigmas + id * 2, grad_integral * d_integral_diu * d_iu_dsu); atomicAdd(grad_sigmas + id * 2 + 1, grad_integral * d_integral_div * d_iv_dsv);
            atomicAdd(grad_opacities + id, integral * grad_opacity_alpha);
        }
    }
}

// Project each Gaussian-camera pair without autograd and mark pairs touching active tiles.
__global__ void selectActivePairsKernel(
    int64_t count, int camera_count, int gaussian_count, int tile_width, int tile_height,
    int width, int height, float near_plane, float far_plane, float radius_clip,
    const float* means, const float* covars, const float* viewmats, const float* intrinsics,
    const int32_t* dense_to_active, int32_t* selected) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const int batch = index / (camera_count * gaussian_count);
    const int remaining = index - static_cast<int64_t>(batch) * camera_count * gaussian_count;
    const int camera = remaining / gaussian_count;
    const int gaussian = remaining - camera * gaussian_count;
    const float* mean = means + (batch * gaussian_count + gaussian) * 3;
    const float* covariance = covars + (batch * gaussian_count + gaussian) * 9;
    const float* view = viewmats + (batch * camera_count + camera) * 16;
    const float* K = intrinsics + (batch * camera_count + camera) * 9;
    const float x_camera = view[0] * mean[0] + view[1] * mean[1] + view[2] * mean[2] + view[3];
    const float y_camera = view[4] * mean[0] + view[5] * mean[1] + view[6] * mean[2] + view[7];
    const float z_camera = view[8] * mean[0] + view[9] * mean[1] + view[10] * mean[2] + view[11];
    const float safe_z = fabsf(z_camera) >= 1e-7f ? z_camera : (z_camera < 0.0f ? -1e-7f : 1e-7f);
    const float fx = K[0], fy = K[4];
    const float mean_x = fx * x_camera / safe_z + K[2];
    const float mean_y = fy * y_camera / safe_z + K[5];
    const float J[6] = {fx / safe_z, 0.0f, -fx * x_camera / (safe_z * safe_z),
                        0.0f, fy / safe_z, -fy * y_camera / (safe_z * safe_z)};
    float camera_covariance[9];
    #pragma unroll
    for (int row = 0; row < 3; ++row) {
        #pragma unroll
        for (int column = 0; column < 3; ++column) {
            float value = 0.0f;
            #pragma unroll
            for (int left = 0; left < 3; ++left) {
                #pragma unroll
                for (int right = 0; right < 3; ++right)
                    value += view[row * 4 + left] * covariance[left * 3 + right] * view[column * 4 + right];
            }
            camera_covariance[row * 3 + column] = value;
        }
    }
    float cov_xx = 0.0f, cov_xy = 0.0f, cov_yy = 0.0f;
    #pragma unroll
    for (int left = 0; left < 3; ++left) {
        #pragma unroll
        for (int right = 0; right < 3; ++right) {
            const float value = camera_covariance[left * 3 + right];
            cov_xx += J[left] * value * J[right];
            cov_xy += J[left] * value * J[3 + right];
            cov_yy += J[3 + left] * value * J[3 + right];
        }
    }
    const float half_trace = 0.5f * (cov_xx + cov_yy);
    const float discriminant = 0.25f * (cov_xx - cov_yy) * (cov_xx - cov_yy) + cov_xy * cov_xy;
    const float lambda_max = fmaxf(half_trace + sqrtf(fmaxf(discriminant, 1e-20f)), 1e-8f);
    const int radius = static_cast<int>(ceilf(3.0f * sqrtf(lambda_max)));
    if (z_camera <= near_plane || z_camera >= far_plane || radius <= radius_clip ||
        mean_x + radius < 0.0f || mean_x - radius >= width ||
        mean_y + radius < 0.0f || mean_y - radius >= height) {
        selected[index] = 0;
        return;
    }
    const int min_x = max(0, min(tile_width, static_cast<int>(floorf((mean_x - radius) / kTileX))));
    const int max_x = max(0, min(tile_width, static_cast<int>(ceilf((mean_x + radius) / kTileX))));
    const int min_y = max(0, min(tile_height, static_cast<int>(floorf((mean_y - radius) / kTileY))));
    const int max_y = max(0, min(tile_height, static_cast<int>(ceilf((mean_y + radius) / kTileY))));
    const int image = batch * camera_count + camera;
    const int dense_tile_base = image * tile_width * tile_height;
    for (int tile_y = min_y; tile_y < max_y; ++tile_y) {
        for (int tile_x = min_x; tile_x < max_x; ++tile_x) {
            if (dense_to_active[dense_tile_base + tile_y * tile_width + tile_x] >= 0) {
                selected[index] = 1;
                return;
            }
        }
    }
    selected[index] = 0;
}

// Compact selected pair ids after the culling prefix scan.
__global__ void emitActivePairsKernel(
    int64_t count, int camera_count, int gaussian_count, const int32_t* selected,
    const int32_t* offsets, int64_t* batch_ids, int64_t* camera_ids,
    int64_t* image_ids, int64_t* gaussian_ids) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count || !selected[index]) return;
    const int batch = index / (camera_count * gaussian_count);
    const int remaining = index - static_cast<int64_t>(batch) * camera_count * gaussian_count;
    const int camera = remaining / gaussian_count;
    const int gaussian = remaining - camera * gaussian_count;
    const int output = offsets[index] - 1;
    batch_ids[output] = batch;
    camera_ids[output] = camera;
    image_ids[output] = batch * camera_count + camera;
    gaussian_ids[output] = gaussian;
}

void checkInputs(const torch::Tensor& means2d, const torch::Tensor& colors) {
    TORCH_CHECK(means2d.is_cuda() && means2d.scalar_type() == torch::kFloat32,
                "batched rasterization requires float32 CUDA tensors");
    TORCH_CHECK(means2d.dim() == 2 && means2d.size(1) == 2, "means2d must be [Q, 2]");
    TORCH_CHECK(colors.dim() == 2 && colors.size(0) == means2d.size(0), "colors must be [Q, D]");
    TORCH_CHECK(colors.size(1) > 0 && colors.size(1) <= kMaxChannels,
                "the fused kernel supports 1 to 32 channels per pass");
    TORCH_CHECK(means2d.size(0) <= std::numeric_limits<int32_t>::max(), "too many projected Gaussians");
}

} // namespace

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
    int64_t height) {
    checkInputs(means2d, colors);
    TORCH_CHECK(basis.sizes() == torch::IntArrayRef({means2d.size(0), 4}), "basis must be [Q, 4]");
    TORCH_CHECK(sigmas.sizes() == torch::IntArrayRef({means2d.size(0), 2}), "sigmas must be [Q, 2]");
    TORCH_CHECK(depths.numel() == means2d.size(0) && radii.numel() == means2d.size(0), "invalid depth/radius shape");
    TORCH_CHECK(opacities.numel() == means2d.size(0) && image_ids.numel() == means2d.size(0), "invalid opacity/image id shape");
    TORCH_CHECK(radii.scalar_type() == torch::kInt32 && image_ids.scalar_type() == torch::kInt64, "invalid index dtypes");
    TORCH_CHECK(backgrounds.dim() == 2 && backgrounds.size(1) == colors.size(1), "backgrounds must be [I, D]");
    c10::cuda::CUDAGuard guard(means2d.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(means2d.get_device()).stream();
    const int64_t count = means2d.size(0);
    const int image_count = backgrounds.size(0);
    const int channels = colors.size(1);
    const int tile_width = (width + kTileX - 1) / kTileX;
    const int tile_height = (height + kTileY - 1) / kTileY;
    TORCH_CHECK(static_cast<uint64_t>(image_count) * tile_width * tile_height <= std::numeric_limits<uint32_t>::max(),
                "image/tile key space exceeds 32 bits");
    auto float_options = means2d.options();
    auto int_options = means2d.options().dtype(torch::kInt32);
    auto long_options = means2d.options().dtype(torch::kInt64);
    auto byte_options = means2d.options().dtype(torch::kUInt8);
    auto output_color = torch::zeros({image_count, height, width, channels}, float_options);
    auto output_alpha = torch::zeros({image_count, height, width, 1}, float_options);
    auto output_depth = torch::zeros({image_count, height, width, 1}, float_options);
    auto final_t = torch::zeros({image_count, height, width}, float_options);
    auto n_contrib = torch::zeros({image_count, height, width}, int_options);
    auto ranges = torch::zeros({image_count * tile_width * tile_height, 2}, int_options);
    auto point_list = torch::empty({0}, int_options);

    if (count > 0) {
        auto tiles_touched = torch::zeros({count}, int_options);
        auto offsets = torch::zeros({count}, int_options);
        countTilesKernel<<<(count + 255) / 256, 256, 0, stream>>>(
            count, tile_width, tile_height, means2d.data_ptr<float>(), radii.data_ptr<int32_t>(), tiles_touched.data_ptr<int32_t>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        size_t scan_bytes = 0;
        cub::DeviceScan::InclusiveSum(nullptr, scan_bytes, tiles_touched.data_ptr<int32_t>(), offsets.data_ptr<int32_t>(), count, stream);
        auto scan_temp = torch::empty({static_cast<int64_t>(scan_bytes)}, byte_options);
        cub::DeviceScan::InclusiveSum(scan_temp.data_ptr(), scan_bytes, tiles_touched.data_ptr<int32_t>(), offsets.data_ptr<int32_t>(), count, stream);
        int32_t intersections = 0;
        C10_CUDA_CHECK(cudaMemcpyAsync(&intersections, offsets.data_ptr<int32_t>() + count - 1, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        C10_CUDA_CHECK(cudaStreamSynchronize(stream));
        TORCH_CHECK(intersections >= 0, "tile intersection count overflowed int32");
        if (intersections > 0) {
            auto keys_unsorted = torch::empty({intersections}, long_options);
            auto keys_sorted = torch::empty({intersections}, long_options);
            auto values_unsorted = torch::empty({intersections}, int_options);
            point_list = torch::empty({intersections}, int_options);
            duplicateKernel<<<(count + 255) / 256, 256, 0, stream>>>(
                count, tile_width, tile_height, means2d.data_ptr<float>(), depths.data_ptr<float>(),
                radii.data_ptr<int32_t>(), image_ids.data_ptr<int64_t>(), offsets.data_ptr<int32_t>(),
                reinterpret_cast<uint64_t*>(keys_unsorted.data_ptr<int64_t>()), values_unsorted.data_ptr<int32_t>());
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            size_t sort_bytes = 0;
            cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes,
                reinterpret_cast<uint64_t*>(keys_unsorted.data_ptr<int64_t>()),
                reinterpret_cast<uint64_t*>(keys_sorted.data_ptr<int64_t>()),
                values_unsorted.data_ptr<int32_t>(), point_list.data_ptr<int32_t>(), intersections, 0, 64, stream);
            auto sort_temp = torch::empty({static_cast<int64_t>(sort_bytes)}, byte_options);
            cub::DeviceRadixSort::SortPairs(sort_temp.data_ptr(), sort_bytes,
                reinterpret_cast<uint64_t*>(keys_unsorted.data_ptr<int64_t>()),
                reinterpret_cast<uint64_t*>(keys_sorted.data_ptr<int64_t>()),
                values_unsorted.data_ptr<int32_t>(), point_list.data_ptr<int32_t>(), intersections, 0, 64, stream);
            identifyRangesKernel<<<(intersections + 255) / 256, 256, 0, stream>>>(
                intersections, reinterpret_cast<uint64_t*>(keys_sorted.data_ptr<int64_t>()), reinterpret_cast<int2*>(ranges.data_ptr<int32_t>()));
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
    }
    const int total_tiles = image_count * tile_width * tile_height;
    const size_t color_shared_bytes = static_cast<size_t>(kBlockSize) * channels * sizeof(float);
    renderForwardKernel<<<total_tiles, dim3(kTileX, kTileY), color_shared_bytes, stream>>>(
        image_count, width, height, tile_width, channels, means2d.data_ptr<float>(), basis.data_ptr<float>(),
        sigmas.data_ptr<float>(), depths.data_ptr<float>(), colors.data_ptr<float>(), opacities.data_ptr<float>(),
        image_ids.data_ptr<int64_t>(), backgrounds.data_ptr<float>(), point_list.data_ptr<int32_t>(),
        reinterpret_cast<int2*>(ranges.data_ptr<int32_t>()), output_color.data_ptr<float>(), output_alpha.data_ptr<float>(),
        output_depth.data_ptr<float>(), final_t.data_ptr<float>(), n_contrib.data_ptr<int32_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {output_color, output_alpha, output_depth, point_list, ranges, final_t, n_contrib};
}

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
    int64_t height) {
    checkInputs(means2d, colors);
    c10::cuda::CUDAGuard guard(means2d.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(means2d.get_device()).stream();
    const int image_count = backgrounds.size(0);
    const int channels = colors.size(1);
    const int tile_width = (width + kTileX - 1) / kTileX;
    const int tile_height = (height + kTileY - 1) / kTileY;
    auto grad_means2d = torch::zeros_like(means2d);
    auto grad_basis = torch::zeros_like(basis);
    auto grad_sigmas = torch::zeros_like(sigmas);
    auto grad_depths = torch::zeros_like(depths);
    auto grad_colors = torch::zeros_like(colors);
    auto grad_opacities = torch::zeros_like(opacities);
    const size_t color_shared_bytes = static_cast<size_t>(kBlockSize) * channels * sizeof(float);
    renderBackwardKernel<<<image_count * tile_width * tile_height, dim3(kTileX, kTileY), color_shared_bytes, stream>>>(
        image_count, width, height, tile_width, channels, means2d.data_ptr<float>(), basis.data_ptr<float>(),
        sigmas.data_ptr<float>(), depths.data_ptr<float>(), colors.data_ptr<float>(), opacities.data_ptr<float>(),
        backgrounds.data_ptr<float>(), point_list.data_ptr<int32_t>(), reinterpret_cast<const int2*>(ranges.data_ptr<int32_t>()),
        final_t.data_ptr<float>(), n_contrib.data_ptr<int32_t>(), grad_color.data_ptr<float>(),
        grad_alpha.data_ptr<float>(), grad_depth.data_ptr<float>(), grad_means2d.data_ptr<float>(),
        grad_basis.data_ptr<float>(), grad_sigmas.data_ptr<float>(), grad_depths.data_ptr<float>(),
        grad_colors.data_ptr<float>(), grad_opacities.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {grad_means2d, grad_basis, grad_sigmas, grad_depths, grad_colors, grad_opacities};
}

// Build reusable selected-pixel tile state for sparse culling and compositing.
SparsePixelPreprocessResult preprocessSparsePixels(
    const torch::Tensor& pixel_indices, int64_t width, int64_t height) {
    TORCH_CHECK(pixel_indices.is_cuda() && pixel_indices.scalar_type() == torch::kInt64 && pixel_indices.dim() == 2,
                "pixel_indices must be a CUDA int64 [I, P] tensor");
    c10::cuda::CUDAGuard guard(pixel_indices.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(pixel_indices.get_device()).stream();
    const int image_count = pixel_indices.size(0);
    const int pixels_per_image = pixel_indices.size(1);
    const int64_t selected_pixels = pixel_indices.numel();
    TORCH_CHECK(selected_pixels <= std::numeric_limits<int32_t>::max(), "too many selected pixels");
    const int tile_width = (width + kTileX - 1) / kTileX;
    const int tile_height = (height + kTileY - 1) / kTileY;
    const int64_t dense_tile_count = static_cast<int64_t>(image_count) * tile_width * tile_height;
    TORCH_CHECK(dense_tile_count <= std::numeric_limits<int32_t>::max(), "image/tile key space exceeds 32 bits");
    auto int_options = pixel_indices.options().dtype(torch::kInt32);
    auto long_options = pixel_indices.options().dtype(torch::kInt64);
    auto byte_options = pixel_indices.options().dtype(torch::kUInt8);
    auto pixel_order = torch::empty({selected_pixels}, int_options);
    auto active_tiles = torch::empty({selected_pixels}, long_options);
    auto pixel_ranges = torch::empty({0, 2}, int_options);
    auto dense_to_active = torch::full({dense_tile_count}, -1, int_options);
    if (selected_pixels == 0) return {pixel_order, active_tiles, pixel_ranges, dense_to_active};
    auto pixel_keys_unsorted = torch::empty({selected_pixels}, long_options);
    auto pixel_keys_sorted = torch::empty({selected_pixels}, long_options);
    auto tile_keys_sorted = torch::empty({selected_pixels}, long_options);
    auto pixel_values_unsorted = torch::empty({selected_pixels}, int_options);
    auto error_flags = torch::zeros({1}, int_options);
    buildPixelTileKeysKernel<<<(selected_pixels + 255) / 256, 256, 0, stream>>>(
        selected_pixels, pixels_per_image, width, height, tile_width, tile_height, pixel_indices.data_ptr<int64_t>(),
        reinterpret_cast<uint64_t*>(pixel_keys_unsorted.data_ptr<int64_t>()), pixel_values_unsorted.data_ptr<int32_t>(),
        error_flags.data_ptr<int32_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    size_t pixel_sort_bytes = 0;
    cub::DeviceRadixSort::SortPairs(nullptr, pixel_sort_bytes,
        reinterpret_cast<uint64_t*>(pixel_keys_unsorted.data_ptr<int64_t>()), reinterpret_cast<uint64_t*>(pixel_keys_sorted.data_ptr<int64_t>()),
        pixel_values_unsorted.data_ptr<int32_t>(), pixel_order.data_ptr<int32_t>(), selected_pixels, 0, 64, stream);
    auto pixel_sort_temp = torch::empty({static_cast<int64_t>(pixel_sort_bytes)}, byte_options);
    cub::DeviceRadixSort::SortPairs(pixel_sort_temp.data_ptr(), pixel_sort_bytes,
        reinterpret_cast<uint64_t*>(pixel_keys_unsorted.data_ptr<int64_t>()), reinterpret_cast<uint64_t*>(pixel_keys_sorted.data_ptr<int64_t>()),
        pixel_values_unsorted.data_ptr<int32_t>(), pixel_order.data_ptr<int32_t>(), selected_pixels, 0, 64, stream);
    detectDuplicatePixelKeysKernel<<<(selected_pixels + 255) / 256, 256, 0, stream>>>(
        selected_pixels, reinterpret_cast<uint64_t*>(pixel_keys_sorted.data_ptr<int64_t>()), error_flags.data_ptr<int32_t>());
    extractImageTileKeysKernel<<<(selected_pixels + 255) / 256, 256, 0, stream>>>(
        selected_pixels, reinterpret_cast<uint64_t*>(pixel_keys_sorted.data_ptr<int64_t>()),
        reinterpret_cast<uint64_t*>(tile_keys_sorted.data_ptr<int64_t>()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    auto run_lengths = torch::empty({selected_pixels}, int_options);
    auto num_runs = torch::empty({1}, int_options);
    size_t run_bytes = 0;
    cub::DeviceRunLengthEncode::Encode(nullptr, run_bytes, reinterpret_cast<uint64_t*>(tile_keys_sorted.data_ptr<int64_t>()),
        reinterpret_cast<uint64_t*>(active_tiles.data_ptr<int64_t>()), run_lengths.data_ptr<int32_t>(), num_runs.data_ptr<int32_t>(), selected_pixels, stream);
    auto run_temp = torch::empty({static_cast<int64_t>(run_bytes)}, byte_options);
    cub::DeviceRunLengthEncode::Encode(run_temp.data_ptr(), run_bytes, reinterpret_cast<uint64_t*>(tile_keys_sorted.data_ptr<int64_t>()),
        reinterpret_cast<uint64_t*>(active_tiles.data_ptr<int64_t>()), run_lengths.data_ptr<int32_t>(), num_runs.data_ptr<int32_t>(), selected_pixels, stream);
    int active_count = 0;
    int32_t host_error_flags = 0;
    C10_CUDA_CHECK(cudaMemcpyAsync(&active_count, num_runs.data_ptr<int32_t>(), sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    C10_CUDA_CHECK(cudaMemcpyAsync(&host_error_flags, error_flags.data_ptr<int32_t>(), sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    C10_CUDA_CHECK(cudaStreamSynchronize(stream));
    TORCH_CHECK(!(host_error_flags & kSparsePixelOutOfRange), "pixel_indices contains an out-of-range pixel id");
    TORCH_CHECK(!(host_error_flags & kSparsePixelDuplicate), "pixel_indices must be unique within each image");
    active_tiles = active_tiles.narrow(0, 0, active_count);
    auto pixel_offsets = torch::empty({active_count}, int_options);
    size_t scan_bytes = 0;
    cub::DeviceScan::InclusiveSum(nullptr, scan_bytes, run_lengths.data_ptr<int32_t>(), pixel_offsets.data_ptr<int32_t>(), active_count, stream);
    auto scan_temp = torch::empty({static_cast<int64_t>(scan_bytes)}, byte_options);
    cub::DeviceScan::InclusiveSum(scan_temp.data_ptr(), scan_bytes, run_lengths.data_ptr<int32_t>(), pixel_offsets.data_ptr<int32_t>(), active_count, stream);
    pixel_ranges = torch::empty({active_count, 2}, int_options);
    offsetsToRangesKernel<<<(active_count + 255) / 256, 256, 0, stream>>>(active_count, pixel_offsets.data_ptr<int32_t>(), reinterpret_cast<int2*>(pixel_ranges.data_ptr<int32_t>()));
    buildActiveTileLookupKernel<<<(active_count + 255) / 256, 256, 0, stream>>>(active_count, active_tiles.data_ptr<int64_t>(), dense_to_active.data_ptr<int32_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {pixel_order, active_tiles, pixel_ranges, dense_to_active};
}

// Select compact Gaussian-camera pairs whose projected bounds overlap active tiles.
ActiveGaussianPairResult selectActiveGaussianPairs(
    const torch::Tensor& means, const torch::Tensor& covars, const torch::Tensor& viewmats,
    const torch::Tensor& intrinsics, const torch::Tensor& dense_to_active, int64_t width,
    int64_t height, double near_plane, double far_plane, double radius_clip) {
    TORCH_CHECK(means.is_cuda() && means.scalar_type() == torch::kFloat32 && means.dim() == 3 && means.size(2) == 3,
                "means must be CUDA float32 [B, N, 3]");
    TORCH_CHECK(covars.sizes() == torch::IntArrayRef({means.size(0), means.size(1), 3, 3}), "covars must be [B, N, 3, 3]");
    TORCH_CHECK(viewmats.sizes().size() == 4 && viewmats.size(0) == means.size(0) && viewmats.size(2) == 4 && viewmats.size(3) == 4,
                "viewmats must be [B, C, 4, 4]");
    TORCH_CHECK(intrinsics.sizes() == torch::IntArrayRef({means.size(0), viewmats.size(1), 3, 3}), "intrinsics must be [B, C, 3, 3]");
    TORCH_CHECK(dense_to_active.is_cuda() && dense_to_active.scalar_type() == torch::kInt32, "dense_to_active must be CUDA int32");
    c10::cuda::CUDAGuard guard(means.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(means.get_device()).stream();
    const int batch_count = means.size(0), gaussian_count = means.size(1), camera_count = viewmats.size(1);
    const int64_t pair_count = static_cast<int64_t>(batch_count) * camera_count * gaussian_count;
    TORCH_CHECK(pair_count <= std::numeric_limits<int32_t>::max(), "too many Gaussian-camera pairs");
    const int tile_width = (width + kTileX - 1) / kTileX;
    const int tile_height = (height + kTileY - 1) / kTileY;
    TORCH_CHECK(dense_to_active.numel() == static_cast<int64_t>(batch_count) * camera_count * tile_width * tile_height,
                "dense_to_active has incompatible shape");
    auto int_options = means.options().dtype(torch::kInt32);
    auto long_options = means.options().dtype(torch::kInt64);
    auto byte_options = means.options().dtype(torch::kUInt8);
    auto selected = torch::zeros({pair_count}, int_options);
    if (pair_count == 0) {
        auto empty = torch::empty({0}, long_options);
        return {empty, empty, empty, empty};
    }
    selectActivePairsKernel<<<(pair_count + 255) / 256, 256, 0, stream>>>(
        pair_count, camera_count, gaussian_count, tile_width, tile_height, width, height,
        static_cast<float>(near_plane), static_cast<float>(far_plane), static_cast<float>(radius_clip),
        means.data_ptr<float>(), covars.data_ptr<float>(), viewmats.data_ptr<float>(), intrinsics.data_ptr<float>(),
        dense_to_active.data_ptr<int32_t>(), selected.data_ptr<int32_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    auto offsets = torch::empty({pair_count}, int_options);
    size_t scan_bytes = 0;
    cub::DeviceScan::InclusiveSum(nullptr, scan_bytes, selected.data_ptr<int32_t>(), offsets.data_ptr<int32_t>(), pair_count, stream);
    auto scan_temp = torch::empty({static_cast<int64_t>(scan_bytes)}, byte_options);
    cub::DeviceScan::InclusiveSum(scan_temp.data_ptr(), scan_bytes, selected.data_ptr<int32_t>(), offsets.data_ptr<int32_t>(), pair_count, stream);
    int32_t active_count = 0;
    C10_CUDA_CHECK(cudaMemcpyAsync(&active_count, offsets.data_ptr<int32_t>() + pair_count - 1, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    C10_CUDA_CHECK(cudaStreamSynchronize(stream));
    auto batch_ids = torch::empty({active_count}, long_options);
    auto camera_ids = torch::empty({active_count}, long_options);
    auto image_ids = torch::empty({active_count}, long_options);
    auto gaussian_ids = torch::empty({active_count}, long_options);
    if (active_count > 0) {
        emitActivePairsKernel<<<(pair_count + 255) / 256, 256, 0, stream>>>(pair_count, camera_count, gaussian_count,
            selected.data_ptr<int32_t>(), offsets.data_ptr<int32_t>(), batch_ids.data_ptr<int64_t>(), camera_ids.data_ptr<int64_t>(),
            image_ids.data_ptr<int64_t>(), gaussian_ids.data_ptr<int64_t>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {batch_ids, camera_ids, image_ids, gaussian_ids};
}

// Render a compact [image, selected-pixel] batch without dense image outputs or dense tile binning.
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
    int64_t height) {
    checkInputs(means2d, colors);
    TORCH_CHECK(basis.sizes() == torch::IntArrayRef({means2d.size(0), 4}), "basis must be [Q, 4]");
    TORCH_CHECK(sigmas.sizes() == torch::IntArrayRef({means2d.size(0), 2}), "sigmas must be [Q, 2]");
    TORCH_CHECK(depths.numel() == means2d.size(0) && radii.numel() == means2d.size(0), "invalid depth/radius shape");
    TORCH_CHECK(opacities.numel() == means2d.size(0) && image_ids.numel() == means2d.size(0), "invalid opacity/image id shape");
    TORCH_CHECK(radii.scalar_type() == torch::kInt32 && image_ids.scalar_type() == torch::kInt64, "invalid index dtypes");
    TORCH_CHECK(backgrounds.dim() == 2 && backgrounds.size(1) == colors.size(1), "backgrounds must be [I, D]");
    TORCH_CHECK(pixel_indices.is_cuda() && pixel_indices.scalar_type() == torch::kInt64 && pixel_indices.dim() == 2,
                "pixel_indices must be a CUDA int64 [I, P] tensor");
    TORCH_CHECK(pixel_indices.size(0) == backgrounds.size(0), "pixel_indices image count must match backgrounds");
    c10::cuda::CUDAGuard guard(means2d.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(means2d.get_device()).stream();
    const int64_t count = means2d.size(0);
    const int image_count = backgrounds.size(0);
    const int channels = colors.size(1);
    const int pixels_per_image = pixel_indices.size(1);
    const int tile_width = (width + kTileX - 1) / kTileX;
    const int tile_height = (height + kTileY - 1) / kTileY;
    TORCH_CHECK(pixel_order.scalar_type() == torch::kInt32 && active_tiles.scalar_type() == torch::kInt64 &&
                pixel_ranges.scalar_type() == torch::kInt32 && dense_to_active.scalar_type() == torch::kInt32,
                "invalid sparse pixel state");
    TORCH_CHECK(pixel_order.numel() == pixel_indices.numel() && pixel_ranges.size(0) == active_tiles.numel() &&
                dense_to_active.numel() == static_cast<int64_t>(image_count) * tile_width * tile_height,
                "sparse pixel state has incompatible shape");
    auto float_options = means2d.options();
    auto int_options = means2d.options().dtype(torch::kInt32);
    auto long_options = means2d.options().dtype(torch::kInt64);
    auto byte_options = means2d.options().dtype(torch::kUInt8);
    auto output_color = torch::zeros({image_count, pixels_per_image, channels}, float_options);
    auto output_alpha = torch::zeros({image_count, pixels_per_image, 1}, float_options);
    auto output_depth = torch::zeros({image_count, pixels_per_image, 1}, float_options);
    auto final_t = torch::zeros({image_count, pixels_per_image}, float_options);
    auto n_contrib = torch::zeros({image_count, pixels_per_image}, int_options);
    auto point_list = torch::empty({0}, int_options);
    auto ranges = torch::empty({0, 2}, int_options);
    const int active_count = active_tiles.numel();

    if (count > 0 && active_count > 0) {
        auto tiles_touched = torch::zeros({count}, int_options);
        auto offsets = torch::zeros({count}, int_options);
        countSparseTilesKernel<<<(count + 255) / 256, 256, 0, stream>>>(
            count, tile_width, tile_height, means2d.data_ptr<float>(), radii.data_ptr<int32_t>(), image_ids.data_ptr<int64_t>(),
            dense_to_active.data_ptr<int32_t>(), tiles_touched.data_ptr<int32_t>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        size_t scan_bytes = 0;
        cub::DeviceScan::InclusiveSum(nullptr, scan_bytes, tiles_touched.data_ptr<int32_t>(), offsets.data_ptr<int32_t>(), count, stream);
        auto scan_temp = torch::empty({static_cast<int64_t>(scan_bytes)}, byte_options);
        cub::DeviceScan::InclusiveSum(scan_temp.data_ptr(), scan_bytes, tiles_touched.data_ptr<int32_t>(), offsets.data_ptr<int32_t>(), count, stream);
        int32_t intersections = 0;
        C10_CUDA_CHECK(cudaMemcpyAsync(&intersections, offsets.data_ptr<int32_t>() + count - 1, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        C10_CUDA_CHECK(cudaStreamSynchronize(stream));
        TORCH_CHECK(intersections >= 0, "tile intersection count overflowed int32");
        if (intersections > 0) {
            auto keys_unsorted = torch::empty({intersections}, long_options);
            auto keys_sorted = torch::empty({intersections}, long_options);
            auto values_unsorted = torch::empty({intersections}, int_options);
            point_list = torch::empty({intersections}, int_options);
            duplicateSparseKernel<<<(count + 255) / 256, 256, 0, stream>>>(
                count, tile_width, tile_height, means2d.data_ptr<float>(), depths.data_ptr<float>(), radii.data_ptr<int32_t>(),
                image_ids.data_ptr<int64_t>(), dense_to_active.data_ptr<int32_t>(), offsets.data_ptr<int32_t>(),
                reinterpret_cast<uint64_t*>(keys_unsorted.data_ptr<int64_t>()), values_unsorted.data_ptr<int32_t>());
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            size_t sort_bytes = 0;
            cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, reinterpret_cast<uint64_t*>(keys_unsorted.data_ptr<int64_t>()),
                reinterpret_cast<uint64_t*>(keys_sorted.data_ptr<int64_t>()), values_unsorted.data_ptr<int32_t>(), point_list.data_ptr<int32_t>(), intersections, 0, 64, stream);
            auto sort_temp = torch::empty({static_cast<int64_t>(sort_bytes)}, byte_options);
            cub::DeviceRadixSort::SortPairs(sort_temp.data_ptr(), sort_bytes, reinterpret_cast<uint64_t*>(keys_unsorted.data_ptr<int64_t>()),
                reinterpret_cast<uint64_t*>(keys_sorted.data_ptr<int64_t>()), values_unsorted.data_ptr<int32_t>(), point_list.data_ptr<int32_t>(), intersections, 0, 64, stream);
            ranges = torch::zeros({active_count, 2}, int_options);
            identifyRangesKernel<<<(intersections + 255) / 256, 256, 0, stream>>>(intersections,
                reinterpret_cast<uint64_t*>(keys_sorted.data_ptr<int64_t>()), reinterpret_cast<int2*>(ranges.data_ptr<int32_t>()));
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
    }
    if (active_count > 0) {
        if (ranges.numel() == 0) ranges = torch::zeros({active_count, 2}, int_options);
        const size_t color_shared_bytes = static_cast<size_t>(kBlockSize) * channels * sizeof(float);
        renderSparseForwardKernel<<<active_count, kBlockSize, color_shared_bytes, stream>>>(
            width, tile_width, tile_height, channels, means2d.data_ptr<float>(), basis.data_ptr<float>(), sigmas.data_ptr<float>(),
            depths.data_ptr<float>(), colors.data_ptr<float>(), opacities.data_ptr<float>(), backgrounds.data_ptr<float>(),
            pixel_indices.data_ptr<int64_t>(), pixel_order.data_ptr<int32_t>(), active_tiles.data_ptr<int64_t>(),
            reinterpret_cast<const int2*>(pixel_ranges.data_ptr<int32_t>()), point_list.data_ptr<int32_t>(),
            reinterpret_cast<const int2*>(ranges.data_ptr<int32_t>()), output_color.data_ptr<float>(), output_alpha.data_ptr<float>(),
            output_depth.data_ptr<float>(), final_t.data_ptr<float>(), n_contrib.data_ptr<int32_t>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {output_color, output_alpha, output_depth, point_list, ranges, final_t, n_contrib,
            pixel_order, active_tiles, pixel_ranges, dense_to_active};
}

// Backpropagate through the compact selected-pixel compositing state.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor, torch::Tensor, torch::Tensor>
rasterizeProjectedSparseBatchedBackward(
    const torch::Tensor& means2d, const torch::Tensor& basis, const torch::Tensor& sigmas,
    const torch::Tensor& depths, const torch::Tensor& colors, const torch::Tensor& opacities,
    const torch::Tensor& image_ids, const torch::Tensor& backgrounds, const torch::Tensor& pixel_indices,
    const torch::Tensor& pixel_order, const torch::Tensor& active_tiles, const torch::Tensor& pixel_ranges,
    const torch::Tensor& point_list, const torch::Tensor& ranges, const torch::Tensor& final_t,
    const torch::Tensor& n_contrib, const torch::Tensor& grad_color, const torch::Tensor& grad_alpha,
    const torch::Tensor& grad_depth, int64_t width, int64_t height) {
    checkInputs(means2d, colors);
    TORCH_CHECK(pixel_indices.dim() == 2 && pixel_indices.scalar_type() == torch::kInt64, "invalid pixel_indices");
    TORCH_CHECK(pixel_order.scalar_type() == torch::kInt32 && active_tiles.scalar_type() == torch::kInt64, "invalid sparse state");
    c10::cuda::CUDAGuard guard(means2d.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(means2d.get_device()).stream();
    const int channels = colors.size(1);
    const int tile_width = (width + kTileX - 1) / kTileX;
    const int tile_height = (height + kTileY - 1) / kTileY;
    auto grad_means2d = torch::zeros_like(means2d), grad_basis = torch::zeros_like(basis), grad_sigmas = torch::zeros_like(sigmas);
    auto grad_depths = torch::zeros_like(depths), grad_colors = torch::zeros_like(colors), grad_opacities = torch::zeros_like(opacities);
    if (active_tiles.numel() > 0) {
        const size_t color_shared_bytes = static_cast<size_t>(kBlockSize) * channels * sizeof(float);
        renderSparseBackwardKernel<<<active_tiles.numel(), kBlockSize, color_shared_bytes, stream>>>(
            width, tile_width, tile_height, channels, means2d.data_ptr<float>(), basis.data_ptr<float>(), sigmas.data_ptr<float>(),
            depths.data_ptr<float>(), colors.data_ptr<float>(), opacities.data_ptr<float>(), backgrounds.data_ptr<float>(),
            pixel_indices.data_ptr<int64_t>(), pixel_order.data_ptr<int32_t>(), active_tiles.data_ptr<int64_t>(),
            reinterpret_cast<const int2*>(pixel_ranges.data_ptr<int32_t>()), point_list.data_ptr<int32_t>(),
            reinterpret_cast<const int2*>(ranges.data_ptr<int32_t>()), final_t.data_ptr<float>(), n_contrib.data_ptr<int32_t>(),
            grad_color.data_ptr<float>(), grad_alpha.data_ptr<float>(), grad_depth.data_ptr<float>(), grad_means2d.data_ptr<float>(),
            grad_basis.data_ptr<float>(), grad_sigmas.data_ptr<float>(), grad_depths.data_ptr<float>(), grad_colors.data_ptr<float>(), grad_opacities.data_ptr<float>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {grad_means2d, grad_basis, grad_sigmas, grad_depths, grad_colors, grad_opacities};
}
