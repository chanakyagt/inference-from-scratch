#include "common.h"

#define TILE 16

__global__ void matmul_naive_elements(const float *a, const float *b, float *out, int m, int k, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m || col >= n) return;
    float total = 0.0f;
    for (int i = 0; i < k; i++) total += a[(size_t)row * k + i] * b[(size_t)i * n + col];
    out[(size_t)row * n + col] = total;
}

__global__ void matmul_tiled_elements(const float *a, const float *b, float *out, int m, int k, int n) {
    __shared__ float a_tile[TILE][TILE], b_tile[TILE][TILE];
    int x = threadIdx.x, y = threadIdx.y, row = blockIdx.y * TILE + y, col = blockIdx.x * TILE + x;
    float total = 0.0f;
    for (int start = 0; start < k; start += TILE) {
        a_tile[y][x] = row < m && start + x < k ? a[(size_t)row * k + start + x] : 0.0f;
        b_tile[y][x] = col < n && start + y < k ? b[(size_t)(start + y) * n + col] : 0.0f;
        __syncthreads();
        for (int i = 0; i < TILE; i++) total += a_tile[y][i] * b_tile[i][x];
        __syncthreads();
    }
    if (row < m && col < n) out[(size_t)row * n + col] = total;
}

EXPORT int matmul(const float *a, const float *b, float *out, int m, int k, int n, int tiled) {
    size_t a_count = (size_t)m * k, b_count = (size_t)k * n, out_count = (size_t)m * n;
    float *device = nullptr;
    cudaError_t error = cudaMalloc(&device, (a_count + b_count + out_count) * sizeof(float));
    if (error != cudaSuccess) return error;
    float *device_b = device + a_count, *device_out = device_b + b_count;
    cudaMemcpy(device, a, a_count * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(device_b, b, b_count * sizeof(float), cudaMemcpyHostToDevice);
    dim3 blocks((n + TILE - 1) / TILE, (m + TILE - 1) / TILE), threads(TILE, TILE);
    if (tiled) matmul_tiled_elements<<<blocks, threads>>>(device, device_b, device_out, m, k, n);
    else matmul_naive_elements<<<blocks, threads>>>(device, device_b, device_out, m, k, n);
    error = cudaMemcpy(out, device_out, out_count * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(device);
    return error;
}
