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
