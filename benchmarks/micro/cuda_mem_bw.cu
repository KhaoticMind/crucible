// Portable CUDA microbenchmark for VRAM D2D bandwidth, PCIe H2D/D2H bandwidth,
// and small-transfer latency. Emits a single JSON object to stdout.

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err = (call);                                             \
        if (err != cudaSuccess) {                                             \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__,          \
                         __LINE__, cudaGetErrorString(err));                  \
            return 1;                                                         \
        }                                                                     \
    } while (0)

__global__ void copy_kernel(const float4* __restrict__ src,
                            float4* __restrict__ dst,
                            std::size_t n) {
    std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = idx; i < n; i += stride) {
        dst[i] = src[i];
    }
}

int main() {
    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_count <= 0) {
        return 1;
    }

    int device = 0;
    CUDA_CHECK(cudaSetDevice(device));

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // 1. VRAM D2D bandwidth (128 MiB per buffer -> 256 MiB moved per pass)
    constexpr std::size_t VRAM_BYTES = 128ULL * 1024ULL * 1024ULL;
    constexpr std::size_t N_F4 = VRAM_BYTES / sizeof(float4);
    float4 *d_src = nullptr, *d_dst = nullptr;
    CUDA_CHECK(cudaMalloc(&d_src, VRAM_BYTES));
    CUDA_CHECK(cudaMalloc(&d_dst, VRAM_BYTES));
    CUDA_CHECK(cudaMemset(d_src, 1, VRAM_BYTES));
    CUDA_CHECK(cudaMemset(d_dst, 0, VRAM_BYTES));

    int threads = 256;
    int blocks = prop.multiProcessorCount * 8;
    // Warmup
    copy_kernel<<<blocks, threads>>>(d_src, d_dst, N_F4);
    CUDA_CHECK(cudaDeviceSynchronize());

    constexpr int D2D_ITERS = 20;
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < D2D_ITERS; ++i) {
        copy_kernel<<<blocks, threads>>>(d_src, d_dst, N_F4);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float d2d_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&d2d_ms, start, stop));
    double vram_gbps = (2.0 * static_cast<double>(VRAM_BYTES) * D2D_ITERS) / (d2d_ms * 1e6);

    // 2. PCIe H2D & D2H bandwidth with pinned host memory (64 MiB)
    constexpr std::size_t PCIE_BYTES = 64ULL * 1024ULL * 1024ULL;
    void* h_pinned = nullptr;
    CUDA_CHECK(cudaMallocHost(&h_pinned, PCIE_BYTES));
    std::memset(h_pinned, 42, PCIE_BYTES);

    // Warmup
    CUDA_CHECK(cudaMemcpy(d_src, h_pinned, PCIE_BYTES, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(h_pinned, d_src, PCIE_BYTES, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());

    constexpr int PCIE_ITERS = 10;
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < PCIE_ITERS; ++i) {
        CUDA_CHECK(cudaMemcpy(d_src, h_pinned, PCIE_BYTES, cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float h2d_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&h2d_ms, start, stop));
    double pcie_h2d_gbps = (static_cast<double>(PCIE_BYTES) * PCIE_ITERS) / (h2d_ms * 1e6);

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < PCIE_ITERS; ++i) {
        CUDA_CHECK(cudaMemcpy(h_pinned, d_src, PCIE_BYTES, cudaMemcpyDeviceToHost));
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float d2h_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&d2h_ms, start, stop));
    double pcie_d2h_gbps = (static_cast<double>(PCIE_BYTES) * PCIE_ITERS) / (d2h_ms * 1e6);

    // 3. Small transfer latency (4 KiB H2D)
    constexpr std::size_t LAT_BYTES = 4096ULL;
    constexpr int LAT_ITERS = 500;
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < LAT_ITERS; ++i) {
        CUDA_CHECK(cudaMemcpy(d_src, h_pinned, LAT_BYTES, cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float lat_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&lat_ms, start, stop));
    double latency_us = (static_cast<double>(lat_ms) * 1000.0) / LAT_ITERS;

    std::printf(
        "{\"vram_bandwidth_gbps\": %.2f, \"pcie_h2d_gbps\": %.2f, "
        "\"pcie_d2h_gbps\": %.2f, \"transfer_latency_us\": %.2f, "
        "\"sm_count\": %d, \"shared_mem_per_block_kb\": %zu}\n",
        vram_gbps,
        pcie_h2d_gbps,
        pcie_d2h_gbps,
        latency_us,
        prop.multiProcessorCount,
        prop.sharedMemPerBlock / 1024ULL);

    cudaFreeHost(h_pinned);
    cudaFree(d_src);
    cudaFree(d_dst);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return 0;
}
